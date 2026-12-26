using System;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class ServiceTests
{
    readonly ITestOutputHelper output;

    public ServiceTests(ITestOutputHelper output) => this.output = output;

    [Fact]
    public async Task NeedleServiceRunsOffTheCallerThread()
    {
        Assets.Require();
        using var service = new NeedleService();
        await service.Start(Assets.Model, File.ReadAllText(Assets.Tools), new NeedleOptions { Threads = 2 });
        var tasks = new[] { service.Complete("what's it like in Lagos right now?"), service.Complete("set a timer for 12 minutes") };
        var results = await Task.WhenAll(tasks);
        Assert.Equal("get_weather", results[0].FunctionCalls[0].Name);
        Assert.Contains(results[1].FunctionCalls, c => c.Name == "set_timer");
    }

    [Fact]
    public async Task RestartReleasesOldResourcesAndFailedOpenKeepsCurrent()
    {
        Assets.Require();
        using var service = new NeedleService();
        var tools = File.ReadAllText(Assets.Tools);
        var options = new NeedleOptions { Threads = 1, AutoDate = false };
        const string query = "set a timer for 12 minutes";
        Model? firstModel = null;
        NeedleSession? firstSession = null;
        Model? secondModel = null;
        NeedleSession? secondSession = null;
        var owner = Private<InferenceThread>(service, "thread");
        var firstState = (Session: 0, Model: 0, Mapping: 0);
        try
        {
            await service.Start(Assets.Model, tools, options);
            firstModel = Private<Model>(service, "model");
            firstSession = Private<NeedleSession>(service, "session");
            Assert.Equal((0, 0, 0), Lifecycle(firstModel, firstSession));
            var before = Assert.Single((await service.Complete(query)).FunctionCalls);
            Assert.Equal("set_timer", before.Name);

            await service.Start(Assets.Model, tools, options);
            secondModel = Private<Model>(service, "model");
            secondSession = Private<NeedleSession>(service, "session");
            Assert.NotSame(firstModel, secondModel);
            Assert.NotSame(firstSession, secondSession);
            firstState = Lifecycle(firstModel, firstSession);
            Assert.Equal((0, 0, 0), Lifecycle(secondModel, secondSession));
            var after = Assert.Single((await service.Complete(query)).FunctionCalls);
            Assert.Equal(before, after);

            // An ordinary failed file open must not replace the working service.
            var missing = Path.Combine(Path.GetDirectoryName(Assets.Model)!, Guid.NewGuid().ToString("N") + ".cact");
            await Assert.ThrowsAsync<FileNotFoundException>(() => service.Start(missing, tools, options));
            Assert.Same(secondModel, Private<Model>(service, "model"));
            Assert.Same(secondSession, Private<NeedleSession>(service, "session"));
            Assert.Equal((0, 0, 0), Lifecycle(secondModel, secondSession));
            await service.Reset();
            Assert.Equal(before, Assert.Single((await service.Complete(query)).FunctionCalls));
        }
        finally
        {
            // On the regressing implementation, release the abandoned pair on
            // the same inference thread so a failing test itself leaks nothing.
            await owner.Run(() =>
            {
                firstSession?.Dispose();
                firstModel?.Dispose();
            });
        }
        service.Dispose();
        var finalState = Lifecycle(secondModel!, secondSession!);
        output.WriteLine($"Restart released resource flags: old={firstState}, current after Dispose={finalState}");
        Assert.Equal((1, 1, 1), finalState);
        Assert.True(firstState == (1, 1, 1),
            $"Restart did not release old session/model/mapping: {firstState}");
    }

    [Fact]
    public async Task FailedSessionInitializationReleasesNewModelAndKeepsWorkingPair()
    {
        Assets.Require();
        var path = Path.Combine(Path.GetTempPath(), $"needle-service-{Guid.NewGuid():N}.cact");
        File.Copy(Assets.Model, path);
        using var service = new NeedleService();
        var owner = Private<InferenceThread>(service, "thread");
        var tools = File.ReadAllText(Assets.Tools);
        var options = new NeedleOptions { Threads = 1, AutoDate = false };
        const string query = "set a timer for 12 minutes";
        Model? originalModel = null;
        NeedleSession? originalSession = null;
        Model? observedModel = null;
        var preserved = false;
        var exclusiveRead = false;
        var beforeMaps = -1;
        var afterMaps = -1;
        var unclosedReplacement = -1;
        try
        {
            beforeMaps = MappingsFor(path);
            await service.Start(Assets.Model, tools, options);
            originalModel = Private<Model>(service, "model");
            originalSession = Private<NeedleSession>(service, "session");
            var before = Assert.Single((await service.Complete(query)).FunctionCalls);
            Assert.Equal("set_timer", before.Name);

            // This is the existing managed context-capacity failure, not a
            // malformed model: the same valid model cannot prime in one token.
            var tooSmall = new NeedleOptions { Threads = 1, AutoDate = false, Context = 1 };
            var error = await Assert.ThrowsAsync<InvalidOperationException>(() => service.Start(path, tools, tooSmall));
            Assert.Equal("context capacity exceeded", error.Message);
            observedModel = Private<Model>(service, "model");
            preserved = ReferenceEquals(originalModel, observedModel);
            if (!preserved) unclosedReplacement = Private<int>(Private<ModelMemory>(observedModel, "memory"), "released");
            Assert.Same(originalSession, Private<NeedleSession>(service, "session"));
            Assert.Equal((0, 0, 0), Lifecycle(originalModel, originalSession));
            afterMaps = MappingsFor(path);
            try
            {
                using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
                exclusiveRead = true;
            }
            catch (IOException) { }
            await service.Reset();
            Assert.Equal(before, Assert.Single((await service.Complete(query)).FunctionCalls));
        }
        finally
        {
            // If stock published an unrelated new model, clean up the abandoned
            // original on its own thread before Dispose closes the current pair.
            try
            {
                if (originalModel != null && observedModel != null && !ReferenceEquals(originalModel, observedModel))
                    await owner.Run(() => { originalSession?.Dispose(); originalModel.Dispose(); });
            }
            finally
            {
                try { service.Dispose(); }
                finally { File.Delete(path); }
            }
        }
        output.WriteLine($"Failed session init: old model preserved={preserved}, read-exclusive reopen={exclusiveRead}, Linux mappings={beforeMaps}->{afterMaps}");
        Assert.True(preserved && exclusiveRead && (beforeMaps < 0 || afterMaps == beforeMaps),
            $"Failed replacement: old model preserved={preserved}, read-exclusive reopen={exclusiveRead}, " +
            $"Linux mappings={beforeMaps}->{afterMaps}, replacement released flag={unclosedReplacement}");
    }

    static int MappingsFor(string path)
    {
        // Optional Linux-native receipt. Read only this test process's mappings
        // and count only the uniquely named temporary model.
        if (!OperatingSystem.IsLinux() || !File.Exists("/proc/self/maps")) return -1;
        var count = 0;
        foreach (var line in File.ReadLines("/proc/self/maps"))
            if (line.EndsWith(path, StringComparison.Ordinal)) count++;
        return count;
    }

    static T Private<T>(object instance, string field) =>
        (T)instance.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(instance)!;

    static (int Session, int Model, int Mapping) Lifecycle(Model model, NeedleSession session) =>
        (Private<int>(session, "disposed"), Private<int>(model, "disposed"),
         Private<int>(Private<ModelMemory>(model, "memory"), "released"));

    [Fact]
    public async Task TinyFrameBudgetRefusesTheCallThroughTheService()
    {
        Assets.Require();
        using var service = new NeedleService();
        await service.Start(Assets.Model, File.ReadAllText(Assets.Tools), new NeedleOptions { Threads = 2, FrameBudget = FrameBudget.FromTokens(2) });
        var result = await service.Complete("what's it like in Lagos right now?");
        Assert.False(result.Success);
        Assert.Equal("the frame budget ran out", result.Error);
    }

    [Fact]
    public async Task SpeechServiceTranscribes()
    {
        var path = Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact");
        using var service = new SpeechService();
        await service.Start(path, 2);
        var result = await service.Transcribe(Wav.Read(Path.Combine(Assets.Root, "ref/audio/record.wav")));
        Assert.Contains("speed of sound", result.Text);
    }

    [Fact]
    public unsafe void ModelsLoadFromMemoryWithoutMmap()
    {
        var bytes = File.ReadAllBytes(Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact"));
        using var model = Model.FromBytes(bytes);
        using var whistle = new Whistle(model, 1);
        Assert.Contains("speed of sound", whistle.Transcribe(Wav.Read(Path.Combine(Assets.Root, "ref/audio/record.wav"))).Text);
    }

    [Fact]
    public async Task DisposedThreadRejectsNewWork()
    {
        var thread = new InferenceThread();
        Assert.Equal(7, await thread.Run(() => 7));
        thread.Dispose();
        Assert.Throws<ObjectDisposedException>(() => { _ = thread.Run(() => 1); });
    }
}

using System;
using System.IO;
using System.Reflection;
using System.Threading.Tasks;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class SpeechRestartServiceTests(ITestOutputHelper output)
{
    static string WhistlePath => Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact");
    static float[] Pcm() => Wav.Read(Path.Combine(Assets.Root, "ref/audio/record.wav"));

    [Fact]
    public async Task RestartDisposesThePreviousSpeechPairAndFailedOpenKeepsCurrent()
    {
        using var service = new SpeechService();
        var owner = Private<InferenceThread>(service, "thread");
        Model? firstModel = null, secondModel = null;
        Whistle? firstWhistle = null, secondWhistle = null;
        var old = (Speech: -1, Model: -1, Mapping: -1);
        var pcm = Pcm();
        try
        {
            await service.Start(WhistlePath, 1);
            firstModel = Private<Model>(service, "model");
            firstWhistle = Private<Whistle>(service, "whistle");
            Assert.Equal((0, 0, 0), Lifecycle(firstModel, firstWhistle));
            var text = (await service.Transcribe(pcm, "en")).Text;
            Assert.Contains("speed of sound", text);

            await service.Start(WhistlePath, 1);
            secondModel = Private<Model>(service, "model");
            secondWhistle = Private<Whistle>(service, "whistle");
            Assert.NotSame(firstModel, secondModel);
            Assert.NotSame(firstWhistle, secondWhistle);
            old = Lifecycle(firstModel, firstWhistle);
            Assert.Equal((0, 0, 0), Lifecycle(secondModel, secondWhistle));
            Assert.Equal(text, (await service.Transcribe(pcm, "en")).Text);

            var missing = Path.Combine(Path.GetDirectoryName(WhistlePath)!, Guid.NewGuid().ToString("N") + ".cact");
            await Assert.ThrowsAsync<FileNotFoundException>(() => service.Start(missing, 1));
            Assert.Same(secondModel, Private<Model>(service, "model"));
            Assert.Same(secondWhistle, Private<Whistle>(service, "whistle"));
            Assert.Equal((0, 0, 0), Lifecycle(secondModel, secondWhistle));
        }
        finally
        {
            try
            {
                await owner.Run(() =>
                {
                    try { firstWhistle?.Dispose(); }
                    finally { firstModel?.Dispose(); }
                });
            }
            finally { service.Dispose(); }
        }

        var current = Lifecycle(secondModel!, secondWhistle!);
        output.WriteLine($"restart old={old}; final current={current}");
        Assert.Equal((1, 1, 1), current);
        Assert.Equal((1, 1, 1), old);
    }

    [Fact]
    public async Task FailedSpeechInitializationReleasesNewModelAndKeepsTheWorkingPair()
    {
        var path = Path.Combine(Path.GetTempPath(), $"speech-service-{Guid.NewGuid():N}.cact");
        File.Copy(Assets.Model, path);
        using var service = new SpeechService();
        var owner = Private<InferenceThread>(service, "thread");
        Model? originalModel = null, observedModel = null;
        Whistle? originalWhistle = null;
        bool preserved = false, exclusive = false;
        var beforeMaps = -1;
        var afterMaps = -1;
        var replacementReleased = -1;
        try
        {
            beforeMaps = MappingsFor(path);
            await service.Start(WhistlePath, 1);
            originalModel = Private<Model>(service, "model");
            originalWhistle = Private<Whistle>(service, "whistle");
            var pcm = Pcm();
            var text = (await service.Transcribe(pcm, "en")).Text;
            Assert.Contains("speed of sound", text);
            var error = await Assert.ThrowsAsync<ArgumentException>(() => service.Start(path, 1));
            Assert.Equal("this .cact has no speech model", error.Message);
            observedModel = Private<Model>(service, "model");
            preserved = ReferenceEquals(originalModel, observedModel);
            if (!preserved) replacementReleased = Private<int>(Private<ModelMemory>(observedModel, "memory"), "released");
            Assert.Same(originalWhistle, Private<Whistle>(service, "whistle"));
            Assert.Equal((0, 0, 0), Lifecycle(originalModel, originalWhistle));
            afterMaps = MappingsFor(path);
            try
            {
                using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
                exclusive = true;
            }
            catch (IOException) { }
            Assert.Equal(text, (await service.Transcribe(pcm, "en")).Text);
        }
        finally
        {
            try
            {
                if (originalModel != null && observedModel != null && !ReferenceEquals(originalModel, observedModel))
                    await owner.Run(() =>
                    {
                        try { originalWhistle?.Dispose(); }
                        finally { originalModel.Dispose(); }
                    });
            }
            finally
            {
                try { service.Dispose(); }
                finally { File.Delete(path); }
            }
        }

        Assert.Equal((1, 1, 1), Lifecycle(originalModel!, originalWhistle!));
        output.WriteLine($"failed init preserved={preserved}; exclusive={exclusive}; maps={beforeMaps}->{afterMaps}; replacement released={replacementReleased}");
        Assert.True(preserved && exclusive && (beforeMaps < 0 || beforeMaps == afterMaps),
            $"failed replacement preserved={preserved}; exclusive={exclusive}; maps={beforeMaps}->{afterMaps}; replacement released={replacementReleased}");
    }

    static int MappingsFor(string path)
    {
        if (!OperatingSystem.IsLinux() || !File.Exists("/proc/self/maps")) return -1;
        int count = 0;
        foreach (var line in File.ReadLines("/proc/self/maps"))
            if (line.EndsWith(path, StringComparison.Ordinal)) count++;
        return count;
    }

    static T Private<T>(object instance, string field) =>
        (T)instance.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(instance)!;

    static (int Speech, int Model, int Mapping) Lifecycle(Model model, Whistle whistle) =>
        (Private<int>(whistle, "disposed"), Private<int>(model, "disposed"),
         Private<int>(Private<ModelMemory>(model, "memory"), "released"));
}

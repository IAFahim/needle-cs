using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Needle.Tests;

internal static unsafe class MallocProbe
{
    static readonly nint Counter = Find();

    public static bool Available => Counter != 0;

    public static long Count => Counter == 0 ? 0 : ((delegate* unmanaged<long>)Counter)();

    static nint Find() =>
        NativeLibrary.TryGetExport(NativeLibrary.GetMainProgramHandle(), "needle_malloc_count", out var address) ? address : 0;
}

internal static class AllocationProbe
{
    public const string Variable = "NEEDLE_ALLOCATION_PROBE";
    static int WarmUpRounds => Tiers.Active == CpuTier.Scalar ? 4 : 20;
    static int MeasuredRounds => Tiers.Active == CpuTier.Scalar ? 20 : 100;

    public readonly record struct Measurement(long CallerThread, long WholeProcess, long NativeCalls, bool NativeCounted, int Unexpected);

    public static Measurement Measure(string mode, int threads)
    {
        Assets.Require();
        using var model = Model.Open(Assets.Model);
        var retrieval = mode == "retrieval";
        var tools = retrieval ? SessionCases.Catalog() : SessionCases.DefaultTools();
        using var session = new NeedleSession(model, tools, new NeedleOptions { Threads = Assets.ThreadsFor(threads), AutoDate = false, RetrievalTopK = 5, JumpForward = mode == "jumpforward" });
        var calls = new byte[4096];
        var reasoning = new byte[4096];
        var response = new byte[4096];
        for (var round = 0; round < WarmUpRounds; round++) Round(session, retrieval, round, calls, reasoning, response);
        GC.Collect();
        GC.WaitForPendingFinalizers();

        var unexpected = 0;
        var nativeBefore = MallocProbe.Count;
        var threadBefore = GC.GetAllocatedBytesForCurrentThread();
        var processBefore = GC.GetTotalAllocatedBytes(true);
        for (var round = 0; round < MeasuredRounds; round++)
            if (Round(session, retrieval, round, calls, reasoning, response) == ReplyStatus.Failed) unexpected++;
        var processAfter = GC.GetTotalAllocatedBytes(true);
        var threadAfter = GC.GetAllocatedBytesForCurrentThread();
        var nativeAfter = MallocProbe.Count;
        return new Measurement(threadAfter - threadBefore, processAfter - processBefore, nativeAfter - nativeBefore, MallocProbe.Available, unexpected);
    }

    static ReplyStatus Round(NeedleSession session, bool retrieval, int round, byte[] calls, byte[] reasoning, byte[] response)
    {
        session.Reset();
        if (retrieval) return session.Complete("set an alarm for seven in the morning"u8, calls, reasoning, response).Status;
        var reply = (round & 1) == 0
            ? session.Complete("what's it like in Lagos right now?"u8, calls, reasoning, response)
            : session.Complete("set a timer for 12 minutes and play some Miles Davis"u8, calls, reasoning, response);
        if ((round & 3) == 0 && reply.Status == ReplyStatus.Called)
            reply = session.CompleteWithToolResult("{\"city\":\"Lagos\",\"temp_c\":27,\"sky\":\"clear\"}"u8, calls, reasoning, response);
        return reply.Status;
    }
}

internal static class AllocationProbeEntry
{
#pragma warning disable CA2255
    [ModuleInitializer]
    internal static void Run()
#pragma warning restore CA2255
    {
        var request = Environment.GetEnvironmentVariable(AllocationProbe.Variable);
        if (request == null) return;
        var parts = request.Split(':');
        var requested = int.Parse(parts[1]);
        var measurement = AllocationProbe.Measure(parts[0], requested);
        Environment.Exit(Report(Console.Out, measurement, requested));
    }

    internal static int Report(TextWriter output, AllocationProbe.Measurement measurement, int requested)
    {
        output.WriteLine($"probe caller={measurement.CallerThread} process={measurement.WholeProcess} native={measurement.NativeCalls} nativeCounted={measurement.NativeCounted} unexpected={measurement.Unexpected} requested={requested} effective={Assets.ThreadsFor(requested)}");
        output.Flush();
        return measurement.CallerThread == 0 && measurement.WholeProcess == 0 && measurement.NativeCalls == 0 && measurement.Unexpected == 0 ? 0 : 1;
    }
}

public sealed class ZeroAllocationTests
{
    static AllocationProbe.Measurement RunInQuietProcess(string mode, int threads)
    {
        Assets.Require();
        var host = Environment.ProcessPath is { } path && Path.GetFileNameWithoutExtension(path) == "dotnet" ? path : Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet";
        var assembly = typeof(ZeroAllocationTests).Assembly.Location;
        var stem = Path.Combine(Path.GetDirectoryName(assembly)!, Path.GetFileNameWithoutExtension(assembly));
        var start = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var argument in new[] { "exec", "--runtimeconfig", stem + ".runtimeconfig.json", "--depsfile", stem + ".deps.json", assembly }) start.ArgumentList.Add(argument);
        start.Environment[AllocationProbe.Variable] = $"{mode}:{threads}";
        using var process = Process.Start(start)!;
        var errorTask = process.StandardError.ReadToEndAsync();
        var outputTask = process.StandardOutput.ReadToEndAsync();
        if (!process.WaitForExit(300_000))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            throw new Xunit.Sdk.XunitException($"probe child hung and was killed; stdout so far: {outputTask.Result}; stderr so far: {errorTask.Result}");
        }
        var output = outputTask.Result;
        var lines = output.Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.True(lines.Length > 0, $"probe child produced no output; stderr: {errorTask.Result}");
        var line = lines[^1].Trim();
        Assert.True(line.StartsWith("probe ", StringComparison.Ordinal), $"{line} {errorTask.Result}");
        var fields = line[6..].Split(' ');
        long Field(int index) => long.Parse(fields[index][(fields[index].IndexOf('=') + 1)..]);
        var measurement = new AllocationProbe.Measurement(Field(0), Field(1), Field(2), fields[3].EndsWith("True", StringComparison.Ordinal), (int)Field(4));
        Assert.Equal(measurement is { CallerThread: 0, WholeProcess: 0, NativeCalls: 0, Unexpected: 0 } ? 0 : 1, process.ExitCode);
        return measurement;
    }

    [Theory]
    [InlineData(1, 0L, 0L, 0L, false, 0, 0)]
    [InlineData(0, 0L, 0L, 0L, true, 0, 0)]
    [InlineData(int.MaxValue, 0L, 0L, 0L, true, 0, 0)]
    [InlineData(1, 32L, 0L, 0L, true, 0, 1)]
    [InlineData(1, 0L, 32L, 0L, true, 0, 1)]
    [InlineData(1, 0L, 0L, 1L, true, 0, 1)]
    [InlineData(1, 0L, 0L, 0L, true, 1, 1)]
    public void ProbeReportsThreadCountsAndExitStatus(int requested, long caller, long wholeProcess, long native, bool nativeCounted, int unexpected, int exitCode)
    {
        using var output = new StringWriter();
        var measurement = new AllocationProbe.Measurement(caller, wholeProcess, native, nativeCounted, unexpected);
        var effective = requested == int.MaxValue ? Environment.ProcessorCount : 1;

        Assert.Equal(exitCode, AllocationProbeEntry.Report(output, measurement, requested));
        Assert.Equal($"probe caller={caller} process={wholeProcess} native={native} nativeCounted={nativeCounted} unexpected={unexpected} requested={requested} effective={effective}{output.NewLine}", output.ToString());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void HundredWarmSpanCallsAllocateNothingManagedOrNative(int threads)
    {
        var measurement = RunInQuietProcess("plain", threads);
        Assert.Equal(0, measurement.Unexpected);
        Assert.Equal(0, measurement.CallerThread);
        Assert.Equal(0, measurement.WholeProcess);
        if (measurement.NativeCounted) Assert.Equal(0, measurement.NativeCalls);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void HundredWarmJumpForwardCallsAllocateNothingManagedOrNative(int threads)
    {
        var measurement = RunInQuietProcess("jumpforward", threads);
        Assert.Equal(0, measurement.Unexpected);
        Assert.Equal(0, measurement.CallerThread);
        Assert.Equal(0, measurement.WholeProcess);
        if (measurement.NativeCounted) Assert.Equal(0, measurement.NativeCalls);
    }

    [Fact]
    public void HundredWarmSpanCallsWithToolRetrievalAllocateNothingManagedOrNative()
    {
        var measurement = RunInQuietProcess("retrieval", 1);
        Assert.Equal(0, measurement.Unexpected);
        Assert.Equal(0, measurement.CallerThread);
        Assert.Equal(0, measurement.WholeProcess);
        if (measurement.NativeCounted) Assert.Equal(0, measurement.NativeCalls);
    }

    [Fact]
    public void StringWrapperAllocatesOnlyTheManagedResult()
    {
        Assets.Require();
        using var model = Model.Open(Assets.Model);
        using var session = new NeedleSession(model, SessionCases.DefaultTools(), new NeedleOptions { Threads = 1, AutoDate = false });
        for (var round = 0; round < 3; round++)
        {
            session.Reset();
            session.Complete("what's it like in Lagos right now?");
        }
        session.Reset();
        var before = GC.GetAllocatedBytesForCurrentThread();
        var result = session.Complete("what's it like in Lagos right now?");
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(result.Success);
        Assert.InRange(allocated, 1, 4096);
    }
}

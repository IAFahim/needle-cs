using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using Xunit;

namespace Needle.Tests;

internal static unsafe class MallocProbe
{
    static readonly nint Counter = Find("needle_malloc_count");
    static readonly nint BeginScope = Find("needle_malloc_scope_begin");
    static readonly nint EndScope = Find("needle_malloc_scope_end");

    public static bool Available => Counter != 0;

    public static long Count => Counter == 0 ? 0 : ((delegate* unmanaged<long>)Counter)();

    static bool HasScope => BeginScope != 0 && EndScope != 0;

    public static long BeginMeasurement()
    {
        if (!HasScope) return Count;
        ((delegate* unmanaged<void>)BeginScope)();
        return 0;
    }

    public static (long Calls, long Runtime, long Outside) EndMeasurement(long baseline, ReadOnlySpan<int> threadIds)
    {
        if (!HasScope) return (Count - baseline, 0, 0);
        long runtime, outside;
        fixed (int* ids = threadIds)
        {
            var total = ((delegate* unmanaged<int*, int, long*, long*, long>)EndScope)(ids, threadIds.Length, &runtime, &outside);
            return (total, runtime, outside);
        }
    }

    static nint Find(string name) =>
        NativeLibrary.TryGetExport(NativeLibrary.GetMainProgramHandle(), name, out var address) ? address : 0;
}

internal static unsafe class WorkerAllocationProbe
{
    public static void Sample(Pool pool, Span<long> samples)
    {
        if (samples.IsEmpty) return;
        var barrier = default(TeamBarrier);
        fixed (long* values = samples)
        {
            var snapshot = new WorkerSnapshot(values, samples.Length);
            pool.RunTeam(&SampleWorker, &snapshot, &barrier);
        }
    }

    readonly struct WorkerSnapshot(long* values, int workers)
    {
        public readonly long* Values = values;
        public readonly int Workers = workers;
    }

    static void SampleWorker(void* context, int member)
    {
        var snapshot = (WorkerSnapshot*)context;
        if (member < snapshot->Workers) snapshot->Values[member] = GC.GetAllocatedBytesForCurrentThread();
    }

    public static long Difference(ReadOnlySpan<long> before, ReadOnlySpan<long> after)
    {
        var bytes = 0L;
        for (var i = 0; i < before.Length; i++) bytes += after[i] - before[i];
        return bytes;
    }
}

internal static class AllocationProbe
{
    public const string Variable = "NEEDLE_ALLOCATION_PROBE";
    static int WarmUpRounds => Tiers.Active == CpuTier.Scalar ? 4 : 20;
    static int MeasuredRounds => Tiers.Active == CpuTier.Scalar ? 20 : 100;

    public readonly record struct Measurement(long CallerThread, long WholeProcess, long NativeCalls, bool NativeCounted, int Unexpected,
        long WorkerThreads = 0, long NativeRuntime = 0, long NativeOutside = 0)
    {
        public long UnattributedNativeCalls => NativeCalls - NativeRuntime;

        public bool Passed => CallerThread == 0 && WholeProcess == 0 && WorkerThreads == 0 && UnattributedNativeCalls == 0 && Unexpected == 0;
    }

    [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "engine")]
    static extern ref Engine SessionEngine(NeedleSession session);

    public static Measurement Measure(string mode, int threads)
    {
        if (mode == "extra-thread") return MeasureExtraThread();
        Assets.Require();
        using var model = Model.Open(Assets.Model);
        var retrieval = mode == "retrieval";
        var tools = retrieval ? SessionCases.Catalog() : SessionCases.DefaultTools();
        using var session = new NeedleSession(model, tools, new NeedleOptions { Threads = Assets.ThreadsFor(threads), AutoDate = false, RetrievalTopK = 5, JumpForward = mode == "jumpforward" });
        var calls = new byte[4096];
        var reasoning = new byte[4096];
        var response = new byte[4096];
        var pool = SessionEngine(session).SharedPool;
        if (pool.WorkerCount > 0)
        {
            for (var members = pool.Members; members > 0; members /= 2)
            {
                pool.PinTeamMembers(members);
                for (var round = 0; round < 2; round++) Round(session, retrieval, round, calls, reasoning, response);
            }
            pool.PinTeamMembers(0);
        }
        for (var round = 0; round < WarmUpRounds; round++) Round(session, retrieval, round, calls, reasoning, response);
        Span<long> workersBefore = stackalloc long[pool.WorkerCount];
        Span<long> workersAfter = stackalloc long[workersBefore.Length];
        WorkerAllocationProbe.Sample(pool, workersBefore);
        Span<int> threadIds = stackalloc int[pool.WorkerCount + 1];
        pool.NativeWorkerIds.AsSpan().CopyTo(threadIds);
        threadIds[^1] = OsThreads.CurrentThreadId();
        var warmNative = MallocProbe.BeginMeasurement();
        _ = MallocProbe.EndMeasurement(warmNative, threadIds);
        _ = GC.GetAllocatedBytesForCurrentThread();
        _ = GC.GetTotalAllocatedBytes(true);
        GC.Collect();
        GC.WaitForPendingFinalizers();

        var unexpected = 0;
        WorkerAllocationProbe.Sample(pool, workersBefore);
        var nativeBefore = MallocProbe.BeginMeasurement();
        var threadBefore = GC.GetAllocatedBytesForCurrentThread();
        var processBefore = GC.GetTotalAllocatedBytes(true);
        for (var round = 0; round < MeasuredRounds; round++)
            if (Round(session, retrieval, round, calls, reasoning, response) == ReplyStatus.Failed) unexpected++;
        var processAfter = GC.GetTotalAllocatedBytes(true);
        var threadAfter = GC.GetAllocatedBytesForCurrentThread();
        WorkerAllocationProbe.Sample(pool, workersAfter);
        var native = MallocProbe.EndMeasurement(nativeBefore, threadIds);
        var workerBytes = WorkerAllocationProbe.Difference(workersBefore, workersAfter);
        return new Measurement(threadAfter - threadBefore, processAfter - processBefore, native.Calls, MallocProbe.Available, unexpected,
            workerBytes, native.Runtime, native.Outside);
    }

    static Measurement MeasureExtraThread()
    {
        using var wake = new AutoResetEvent(false);
        using var completed = new AutoResetEvent(false);
        var extraThread = new Thread(() =>
        {
            for (var round = 0; round < 2; round++)
            {
                wake.WaitOne();
                Marshal.FreeHGlobal(Marshal.AllocHGlobal(40));
                GC.KeepAlive(new byte[32]);
                completed.Set();
            }
            wake.WaitOne();
        }) { IsBackground = true, Name = "needle-extra" };
        extraThread.Start();
        wake.Set();
        completed.WaitOne();

        Span<int> threadIds = stackalloc int[] { OsThreads.CurrentThreadId() };
        var warmNative = MallocProbe.BeginMeasurement();
        _ = MallocProbe.EndMeasurement(warmNative, threadIds);
        _ = GC.GetAllocatedBytesForCurrentThread();
        _ = GC.GetTotalAllocatedBytes(true);

        var nativeBefore = MallocProbe.BeginMeasurement();
        var threadBefore = GC.GetAllocatedBytesForCurrentThread();
        var processBefore = GC.GetTotalAllocatedBytes(true);
        wake.Set();
        completed.WaitOne();
        var processAfter = GC.GetTotalAllocatedBytes(true);
        var threadAfter = GC.GetAllocatedBytesForCurrentThread();
        var native = MallocProbe.EndMeasurement(nativeBefore, threadIds);
        wake.Set();
        extraThread.Join();

        return new Measurement(threadAfter - threadBefore, processAfter - processBefore, native.Calls, MallocProbe.Available, 0,
            NativeRuntime: native.Runtime, NativeOutside: native.Outside);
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
        output.WriteLine($"probe caller={measurement.CallerThread} process={measurement.WholeProcess} native={measurement.NativeCalls} nativeCounted={measurement.NativeCounted} unexpected={measurement.Unexpected} requested={requested} effective={Assets.ThreadsFor(requested)} workers={measurement.WorkerThreads} nativeRuntime={measurement.NativeRuntime} nativeOutside={measurement.NativeOutside}");
        output.Flush();
        return measurement.Passed ? 0 : 1;
    }
}

public sealed class ZeroAllocationTests
{
    static AllocationProbe.Measurement RunInQuietProcess(string mode, int threads)
    {
        var host = Environment.ProcessPath is { } path && Path.GetFileNameWithoutExtension(path) == "dotnet" ? path : Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet";
        var assembly = typeof(ZeroAllocationTests).Assembly.Location;
        var stem = Path.Combine(Path.GetDirectoryName(assembly)!, Path.GetFileNameWithoutExtension(assembly));
        var start = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        foreach (var argument in new[] { "exec", "--runtimeconfig", stem + ".runtimeconfig.json", "--depsfile", stem + ".deps.json", assembly }) start.ArgumentList.Add(argument);
        start.Environment[AllocationProbe.Variable] = $"{mode}:{threads}";
        var counterPath = Environment.GetEnvironmentVariable("NEEDLE_MALLOC_COUNTER");
        if (counterPath is not null) start.Environment["LD_PRELOAD"] = counterPath;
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
        var measurement = new AllocationProbe.Measurement(Field(0), Field(1), Field(2), fields[3].EndsWith("True", StringComparison.Ordinal), (int)Field(4),
            Field(7), Field(8), Field(9));
        Assert.True(counterPath is null || measurement.NativeCounted, $"The probe did not load the native allocator counter. {line} {errorTask.Result}");
        Assert.Equal(measurement.Passed ? 0 : 1, process.ExitCode);
        return measurement;
    }

    [Theory]
    [InlineData(1, 0L, 0L, 0L, false, 0, 0L, 0L, 0L, 0)]
    [InlineData(0, 0L, 0L, 0L, true, 0, 0L, 0L, 0L, 0)]
    [InlineData(int.MaxValue, 0L, 0L, 0L, true, 0, 0L, 0L, 0L, 0)]
    [InlineData(1, 32L, 32L, 0L, true, 0, 0L, 0L, 0L, 1)]
    [InlineData(4, 0L, 32L, 0L, true, 0, 32L, 0L, 0L, 1)]
    [InlineData(4, 0L, 32L, 0L, true, 0, 0L, 0L, 0L, 1)]
    [InlineData(1, 0L, 0L, 3L, true, 0, 0L, 1L, 1L, 1)]
    [InlineData(1, 0L, 0L, 1L, true, 0, 0L, 0L, 1L, 1)]
    [InlineData(1, 0L, 0L, 1L, true, 0, 0L, 1L, 1L, 0)]
    [InlineData(1, 0L, 0L, 0L, true, 1, 0L, 0L, 0L, 1)]
    public void ProbeReportsThreadCountsAndExitStatus(int requested, long caller, long wholeProcess, long native, bool nativeCounted,
        int unexpected, long workers, long nativeRuntime, long nativeOutside, int exitCode)
    {
        using var output = new StringWriter();
        var measurement = new AllocationProbe.Measurement(caller, wholeProcess, native, nativeCounted, unexpected, workers, nativeRuntime, nativeOutside);
        var effective = Assets.ThreadsFor(requested);

        Assert.Equal(exitCode, AllocationProbeEntry.Report(output, measurement, requested));
        Assert.Equal($"probe caller={caller} process={wholeProcess} native={native} nativeCounted={nativeCounted} unexpected={unexpected} requested={requested} effective={effective} workers={workers} nativeRuntime={nativeRuntime} nativeOutside={nativeOutside}{output.NewLine}", output.ToString());
    }

    static void AssertNoAllocations(AllocationProbe.Measurement measurement)
    {
        Assert.Equal(0, measurement.Unexpected);
        Assert.Equal(0, measurement.CallerThread);
        Assert.Equal(0, measurement.WorkerThreads);
        Assert.Equal(0, measurement.WholeProcess);
        Assert.True(measurement.UnattributedNativeCalls == 0, $"Native calls [{measurement.NativeCalls} total, {measurement.NativeRuntime} runtime, {measurement.NativeOutside} outside measured threads].");
    }

    [Fact]
    public unsafe void AllocationOnPoolWorkerFailsTheProbe()
    {
        using var pool = new Pool(2);
        Span<long> before = stackalloc long[pool.WorkerCount];
        Span<long> after = stackalloc long[pool.WorkerCount];
        var barrier = default(TeamBarrier);
        pool.RunTeam(&AllocateOnFirstWorker, null, &barrier);
        WorkerAllocationProbe.Sample(pool, before);
        pool.RunTeam(&AllocateOnFirstWorker, null, &barrier);
        WorkerAllocationProbe.Sample(pool, after);
        var workerBytes = WorkerAllocationProbe.Difference(before, after);
        var measurement = new AllocationProbe.Measurement(0, workerBytes, 0, false, 0, workerBytes);
        Assert.True(workerBytes > 0);
        Assert.False(measurement.Passed);
    }

    static unsafe void AllocateOnFirstWorker(void* context, int member)
    {
        if (member == 0) GC.KeepAlive(new byte[1]);
    }

    [Fact]
    public void AllocationsOnExtraNeedleThreadFailTheProbe()
    {
        var measurement = RunInQuietProcess("extra-thread", 1);
        Assert.Equal(0, measurement.CallerThread);
        Assert.Equal(0, measurement.WorkerThreads);
        Assert.True(measurement.WholeProcess > 0);
        Assert.False(measurement.Passed);
        if (measurement.NativeCounted)
        {
            Assert.True(measurement.NativeOutside > 0);
            Assert.True(measurement.UnattributedNativeCalls > 0);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void HundredWarmSpanCallsAllocateNothingManagedOrNative(int threads)
    {
        AssertNoAllocations(RunInQuietProcess("plain", threads));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void HundredWarmJumpForwardCallsAllocateNothingManagedOrNative(int threads)
    {
        AssertNoAllocations(RunInQuietProcess("jumpforward", threads));
    }

    [Fact]
    public void HundredWarmSpanCallsWithToolRetrievalAllocateNothingManagedOrNative()
    {
        AssertNoAllocations(RunInQuietProcess("retrieval", 1));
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

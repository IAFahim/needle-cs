using System;
using System.Runtime;
using System.Runtime.CompilerServices;
using System.Threading;

if (Environment.Version.ToString() != "10.0.16" || args.Length != 1 || args[0] is not ("normal" or "nonconcurrent")) return 2;
bool concurrent = args[0] == "normal";
for (var i = 0; i < 8; i++) { Empty(); AllocateOne(); }
var quiet = AllocationDelta();
var quietEmpty = Empty();
long initial = GC.GetGCMemoryInfo(GCKind.Background).Index;
using var ready = new ManualResetEventSlim();
using var stop = new CancellationTokenSource(TimeSpan.FromSeconds(18));
Exception? error = null;
var t = new Thread(() =>
{
    try
    {
        var roots = new object[196608];
        for (int i = 0; i < roots.Length; i++) roots[i] = new byte[48];
        byte[][] ring = new byte[12][];
        for (int i = 0; i < ring.Length; i++) ring[i] = new byte[786432];
        GC.Collect(2, GCCollectionMode.Forced, true, false);
        ready.Set();
        for (int i = 0; i < 256 && !stop.IsCancellationRequested; i++)
        {
            ring[i % ring.Length] = new byte[786432];
            GC.Collect(2, GCCollectionMode.Forced, false, false);
            Thread.Sleep(4);
        }
        GC.KeepAlive(roots);
        GC.KeepAlive(ring);
    }
    catch (Exception e) { error = e; ready.Set(); }
}) { IsBackground = true };
var falseWindows = 0;
var maxBytes = 0L;
var truePositiveWindows = 0;
t.Start();
var started = ready.Wait(TimeSpan.FromSeconds(5));
if (started)
{
    for (int i = 0; i < 192 && !stop.IsCancellationRequested; i++)
    {
        var anchor = AllocateOne();
        long delta = Empty();
        GC.KeepAlive(anchor);
        if (delta != 0) { falseWindows++; maxBytes = Math.Max(maxBytes, delta); }
        if (AllocationDelta() >= quiet && quiet > 0) truePositiveWindows++;
    }
}
stop.Cancel();
bool joined = t.Join(TimeSpan.FromSeconds(5));
long final = GC.GetGCMemoryInfo(GCKind.Background).Index;
int controls = started && joined && error is null && quiet > 0 && quietEmpty == 0 && truePositiveWindows > 0
    && (concurrent ? final > initial : final == initial) ? 1 : 0;
Console.WriteLine($"meter={args[0]} runtime={Environment.Version} server={GCSettings.IsServerGC} bgc={initial}->{final} empty_nonzero={falseWindows} empty_max_bytes={maxBytes} quiet_real_bytes={quiet} real_positive_windows={truePositiveWindows} controls={controls}");
if (controls == 0) return 2;
return 0;

[MethodImpl(MethodImplOptions.NoInlining)]
static long Empty()
{
    long before = GC.GetAllocatedBytesForCurrentThread();
    Thread.SpinWait(85000);
    return GC.GetAllocatedBytesForCurrentThread() - before;
}

[MethodImpl(MethodImplOptions.NoInlining)]
static object AllocateOne() => new byte[127];

[MethodImpl(MethodImplOptions.NoInlining)]
static long AllocationDelta()
{
    long before = GC.GetAllocatedBytesForCurrentThread();
    var anchor = AllocateOne();
    long after = GC.GetAllocatedBytesForCurrentThread();
    GC.KeepAlive(anchor);
    return after - before;
}

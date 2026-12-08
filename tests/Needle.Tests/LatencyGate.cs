using System;
using System.Diagnostics;
using System.Threading;

namespace Needle.Tests;

internal static class LatencyGate
{
    internal static bool Enabled => Environment.GetEnvironmentVariable("NEEDLE_LATENCY_GATES") == "1";

    internal static bool InjectSlowdown => Environment.GetEnvironmentVariable("NEEDLE_LATENCY_INJECT_2X") == "1";

    internal static long Elapsed(long start, bool injectSlowdown)
    {
        var elapsed = Stopwatch.GetTimestamp() - start;
        if (!injectSlowdown) return elapsed;

        var delayed = elapsed;
        while (delayed < 2 * elapsed)
        {
            Thread.SpinWait(1);
            delayed = Stopwatch.GetTimestamp() - start;
        }
        return delayed;
    }
}

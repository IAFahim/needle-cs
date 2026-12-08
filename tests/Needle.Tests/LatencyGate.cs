using System;
using System.Diagnostics;
using System.Threading;

namespace Needle.Tests;

internal static class LatencyGate
{
    internal static bool Enabled => Environment.GetEnvironmentVariable("NEEDLE_LATENCY_GATES") == "1";

    internal static bool InjectSlowdown => Environment.GetEnvironmentVariable("NEEDLE_LATENCY_INJECT_2X") == "1";

    internal const double PingPongCeilingMicroseconds = 20.0;

    internal const double RatioLimit = 1.5;

    internal static string? PingPongViolation(double sharedUs, double localUs)
    {
        if (sharedUs > PingPongCeilingMicroseconds)
            return $"shared ping-pong must stay at or below {PingPongCeilingMicroseconds:F2}us: {sharedUs:F2}us (local {localUs:F2}us)";
        if (sharedUs / localUs >= RatioLimit)
            return $"shared ping-pong must stay below {RatioLimit:F2}x local: {sharedUs:F2}us vs {localUs:F2}us ({sharedUs / localUs:F2}x)";
        return null;
    }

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

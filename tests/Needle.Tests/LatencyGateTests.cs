using System.Diagnostics;
using Xunit;

namespace Needle.Tests;

public sealed class LatencyGateTests
{
    [Fact]
    public void HealthyPingPongPasses()
    {
        Assert.Null(LatencyGate.PingPongViolation(9.0, 8.0));
    }

    [Fact]
    public void SlowingBothLegsTripsTheAbsoluteCeiling()
    {
        Assert.NotNull(LatencyGate.PingPongViolation(2 * 12.0, 2 * 11.0));
        Assert.NotNull(LatencyGate.PingPongViolation(500.0, 480.0));
    }

    [Fact]
    public void SlowingOnlySharedTripsTheRatio()
    {
        Assert.NotNull(LatencyGate.PingPongViolation(15.0, 8.0));
    }

    [Fact]
    public void InjectedSlowdownAtLeastDoublesElapsedTime()
    {
        var start = Stopwatch.GetTimestamp() - Stopwatch.Frequency / 1000;
        var plain = LatencyGate.Elapsed(start, false);
        var slowed = LatencyGate.Elapsed(start, true);
        Assert.True(slowed >= 2 * (Stopwatch.Frequency / 1000), $"{slowed} vs {plain}");
    }
}

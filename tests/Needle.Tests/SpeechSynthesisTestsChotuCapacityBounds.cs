using System;
using Xunit;

namespace Needle.Tests;

public sealed class SpeechSynthesisTestsChotuCapacityBounds
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 27000)]
    [InlineData(8, 216000)]
    [InlineData(64, 1728000)]
    [InlineData(256, 6912000)]
    [InlineData(4096, 110592000)]
    [InlineData(79535, 2147445000)]
    [InlineData(79536, 2147472000)]
    public void MaximumSamplesMatchesRepresentableCount(int commit, int expected)
    {
        Assert.Equal((long)commit * 90 * 300, (long)expected);
        Assert.Equal(expected, ChotuStream.MaxSamples(commit));
    }

    [Theory]
    [InlineData(79537)]
    [InlineData(159072)]
    [InlineData(159073)]
    [InlineData(159074)]
    [InlineData(536870912)]
    [InlineData(int.MaxValue)]
    public void UnrepresentableMaximumSamplesRejectsBeforeBufferSizing(int commit)
    {
        long required = (long)commit * 90 * 300;
        Assert.True(required > int.MaxValue);
        int? result = null;
        var error = global::Xunit.Record.Exception(() => { result = ChotuStream.MaxSamples(commit); });
        Assert.True(error is OverflowException or ArgumentOutOfRangeException,
            $"More than Int32.MaxValue samples must be rejected: {commit} needs {required}, returned {result?.ToString() ?? error?.GetType().Name ?? "nothing"}.");
    }
}

using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

[Collection(nameof(SpeechTests))]
public sealed class WavTestsEmptyInputResampler
{
    readonly ITestOutputHelper report;
    public WavTestsEmptyInputResampler(ITestOutputHelper report) => this.report = report;

    [Fact]
    public void ZeroOutputResamplingDoesNotAllocateOrEvictPreparedKernel()
    {
        var input = new float[96];
        for (var i = 0; i < input.Length; i++) input[i] = ((i * 37) % 101 - 50) / 50f;
        var prepared = new float[35];
        Array.Fill(prepared, -3.25f);
        float[] guard = { 4f, -0.5f, 8f };
        var original = (float[])guard.Clone();
        Wav.Resample(ReadOnlySpan<float>.Empty, 44100, 16000, guard);
        Wav.Resample(guard.AsSpan(1, 1), 22050, 16000, guard);
        Wav.Resample(input, 48000, 16000, prepared);
        var expected = (float[])prepared.Clone();

        var before = GC.GetAllocatedBytesForCurrentThread();
        var empty = Wav.Resample(ReadOnlySpan<float>.Empty, 44100, 16000, guard);
        var afterEmpty = GC.GetAllocatedBytesForCurrentThread();
        var shortInput = Wav.Resample(guard.AsSpan(1, 1), 22050, 16000, guard);
        var afterShort = GC.GetAllocatedBytesForCurrentThread();
        var ordinary = Wav.Resample(input, 48000, 16000, prepared);
        var afterOrdinary = GC.GetAllocatedBytesForCurrentThread();

        var emptyBytes = afterEmpty - before;
        var shortBytes = afterShort - afterEmpty;
        var ordinaryBytes = afterOrdinary - afterShort;
        report.WriteLine($"empty={emptyBytes} short={shortBytes} prepared={ordinaryBytes} ordinary={ordinary} bits={Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(prepared.AsSpan())))}");
        Assert.Equal(0, empty);
        Assert.Equal(0, shortInput);
        Assert.Equal(32, ordinary);
        Assert.Equal(original, guard);
        Assert.Equal(expected, prepared);
        Assert.Equal(-3.25f, prepared[32]);
        Assert.Equal(-3.25f, prepared[34]);
        Assert.True(emptyBytes == 0 && shortBytes == 0 && ordinaryBytes == 0,
            $"Zero output changed managed allocation or evicted the prepared kernel: empty={emptyBytes}, short={shortBytes}, prepared={ordinaryBytes}");
    }

    [Theory]
    [InlineData(8000, 0)]
    [InlineData(16000, 0)]
    [InlineData(22050, 1)]
    [InlineData(44100, 0)]
    [InlineData(48000, 2)]
    [InlineData(96000, 5)]
    public void ValidZeroOutputLeavesEveryDestinationValueUnchanged(int rate, int samples)
    {
        float[] backing = { 1f, 2f, 3f, 4f, 5f, 6f };
        var original = (float[])backing.Clone();
        Assert.Equal(0, Wav.ResampledLength(samples, rate, Wav.SampleRate));
        Assert.Equal(0, Wav.Resample(backing.AsSpan(0, samples), rate, Wav.SampleRate, backing));
        Assert.Equal(original, backing);
        Assert.Equal(0, Wav.Resample(backing.AsSpan(0, samples), rate, Wav.SampleRate, Span<float>.Empty));
        Assert.Equal(original, backing);
    }

    [Fact]
    public void ZeroOutputRetainsRateValidationAndNormalIdentity()
    {
        float[] guard = { 0.25f, -0.5f, 0.75f };
        float[] empty = Array.Empty<float>();
        Assert.Equal("from", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.Resample(empty, 0, 16000, guard)).ParamName);
        Assert.Equal("to", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.Resample(empty, 48000, 0, guard)).ParamName);
        Assert.Equal("samples", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.ResampledLength(int.MaxValue, 16000, 48000)).ParamName);
        Assert.Equal("output", Assert.Throws<ArgumentException>(() => Wav.Resample(guard, 16000, 48000, empty)).ParamName);
        Assert.Equal(new[] { 0.25f, -0.5f, 0.75f }, guard);
        Assert.Same(empty, Wav.Resample(empty, 44100, 16000));
        Assert.Same(guard, Wav.Resample(guard, 16000, 16000));
        var copy = new float[4];
        copy[3] = -7f;
        Assert.Equal(3, Wav.Resample(guard, 16000, 16000, copy));
        Assert.Equal(new[] { 0.25f, -0.5f, 0.75f, -7f }, copy);
    }
}

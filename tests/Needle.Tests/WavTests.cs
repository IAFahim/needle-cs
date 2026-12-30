using System;
using System.IO;
using Xunit;

namespace Needle.Tests;

[Collection(nameof(SpeechTests))]
public sealed class WavTests
{
    static byte[] WavBytes(ushort tag, ushort channels, uint rate, ushort blockAlign, int fmtLength = 16, int dataBytes = 4)
    {
        var fmt = new byte[fmtLength];
        BitConverter.GetBytes(tag).CopyTo(fmt, 0);
        if (fmtLength >= 4) BitConverter.GetBytes(channels).CopyTo(fmt, 2);
        if (fmtLength >= 8) BitConverter.GetBytes(rate).CopyTo(fmt, 4);
        if (fmtLength >= 14) BitConverter.GetBytes(blockAlign).CopyTo(fmt, 12);
        var bytes = new System.Collections.Generic.List<byte>();
        bytes.AddRange("RIFF"u8.ToArray());
        bytes.AddRange(BitConverter.GetBytes(4 + 8 + fmtLength + 8 + dataBytes));
        bytes.AddRange("WAVE"u8.ToArray());
        bytes.AddRange("fmt "u8.ToArray());
        bytes.AddRange(BitConverter.GetBytes(fmtLength));
        bytes.AddRange(fmt);
        bytes.AddRange("data"u8.ToArray());
        bytes.AddRange(BitConverter.GetBytes(dataBytes));
        bytes.AddRange(new byte[dataBytes]);
        return bytes.ToArray();
    }

    static float[] DirectSinc(float[] input, int from, int to)
    {
        var ratio = (double)to / from;
        var scale = Math.Min(1.0, ratio);
        var radius = 24 / scale;
        var output = new float[checked((int)((long)input.Length * to / from))];
        for (var n = 0; n < output.Length; n++)
        {
            var center = n / ratio;
            double sum = 0, weight = 0;
            for (var i = Math.Max(0, (int)Math.Ceiling(center - radius)); i <= Math.Min(input.Length - 1, (int)Math.Floor(center + radius)); i++)
            {
                var t = (i - center) * scale;
                var sinc = t == 0 ? 1.0 : Math.Sin(Math.PI * t) / (Math.PI * t);
                var kernel = sinc * (0.5 + 0.5 * Math.Cos(Math.PI * (i - center) / radius));
                sum += input[i] * kernel;
                weight += kernel;
            }
            output[n] = (float)(weight == 0 ? 0 : sum / weight);
        }
        return output;
    }

    [Theory]
    [InlineData(44007, 44007, 16000, 16000)]
    [InlineData(531, 1062, 16000, 8000)]
    [InlineData(44100, 44100, 16000, 16000)]
    [InlineData(48001, 48000, 16000, 16000)]
    [InlineData(int.MaxValue, 16000, 16000, int.MaxValue)]
    [InlineData(int.MaxValue, 2, 1, 1073741823)]
    public void ResampledLengthUsesTheExactRationalFloor(int samples, int from, int to, int expected)
    {
        Assert.Equal(expected, Wav.ResampledLength(samples, from, to));
    }

    [Fact]
    public void AOneSecondRecordingResamplesToExactlyOneSecond()
    {
        var input = new float[44007];
        Array.Fill(input, 0.5f);
        var actual = Wav.Resample(input, 44007, 16000);
        Assert.Equal(16000, actual.Length);
        foreach (float sample in actual) Assert.InRange(sample, 0.49999f, 0.50001f);
    }

    [Fact]
    public void ResampledLengthRejectsUnrepresentableOutputBeforeAllocation()
    {
        Assert.Equal("samples", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.ResampledLength(int.MaxValue, 16000, 48000)).ParamName);
    }

    [Fact]
    public void ArrayResamplingValidatesRatesEvenWhenNoConversionIsNeeded()
    {
        var input = new[] { 0.5f };
        var empty = Array.Empty<float>();
        Assert.Equal("from", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.Resample(input, 0, 0)).ParamName);
        Assert.Equal("from", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.Resample(empty, -1, 16000)).ParamName);
        Assert.Equal("to", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.Resample(empty, 16000, 0)).ParamName);
        Assert.Same(input, Wav.Resample(input, 16000, 16000));
        Assert.Same(empty, Wav.Resample(empty, 44100, 16000));
    }

    [Fact]
    public void MetadataLengthMatchesIntegerArithmeticWithoutAllocatingSamples()
    {
        var random = new Random(13);
        for (var i = 0; i < 512; i++)
        {
            var samples = random.Next(0, int.MaxValue);
            var from = random.Next(1, int.MaxValue);
            var to = random.Next(1, int.MaxValue);
            var expected = (System.Numerics.BigInteger)samples * to / from;
            if (expected > int.MaxValue)
                Assert.Equal("samples", Assert.Throws<ArgumentOutOfRangeException>(() => Wav.ResampledLength(samples, from, to)).ParamName);
            else
                Assert.Equal((int)expected, Wav.ResampledLength(samples, from, to));
        }
    }

    [Fact]
    public void SpanAndArrayAgreeAtAnExactBoundaryWithoutWritingPastTheOutput()
    {
        var input = new float[531];
        Array.Fill(input, 0.25f);
        var output = new float[8001];
        Array.Fill(output, -0.75f);
        Assert.Equal(8000, Wav.Resample(input, 1062, 16000, output));
        var allocated = Wav.Resample(input, 1062, 16000);
        Assert.Equal(8000, allocated.Length);
        for (var i = 0; i < allocated.Length; i++)
        {
            Assert.Equal(allocated[i], output[i]);
            Assert.InRange(output[i], 0.24999f, 0.25001f);
        }
        Assert.Equal(-0.75f, output[8000]);
        Assert.Throws<ArgumentException>(() => Wav.Resample(input, 1062, 16000, new float[7999]));
    }

    [Theory]
    [InlineData(48000, 16000, 0, 0)]
    [InlineData(48000, 16000, 3, 1)]
    [InlineData(44101, 16000, 0, 4)]
    [InlineData(16000, 48000, 4, 0)]
    [InlineData(16000, 16000, 0, 3)]
    [InlineData(16000, 16000, 3, 0)]
    public void OverlappingSpanResamplingMatchesIndependentInput(int from, int to, int inputStart, int outputStart)
    {
        const int inputLength = 96;
        int outputLength = Wav.ResampledLength(inputLength, from, to);
        var backing = new float[Math.Max(inputStart + inputLength, outputStart + outputLength + 3)];
        Array.Fill(backing, -3.25f);
        for (int i = 0; i < inputLength; i++) backing[inputStart + i] = ((i * 37) % 101 - 50) / 50f;
        var before = (float[])backing.Clone();
        var expected = Wav.Resample(before.AsSpan(inputStart, inputLength).ToArray(), from, to);
        int written = Wav.Resample(backing.AsSpan(inputStart, inputLength), from, to,
            backing.AsSpan(outputStart, outputLength + 3));
        Assert.Equal(outputLength, written);
        Assert.Equal(expected, backing.AsSpan(outputStart, written).ToArray());
        for (int i = 0; i < backing.Length; i++)
            if (i < outputStart || i >= outputStart + written) Assert.Equal(before[i], backing[i]);
    }

    [Fact]
    public void UnwrittenDestinationOverlapDoesNotAllocateOrChangeInput()
    {
        const int inputStart = 40, inputLength = 96, from = 48000, to = 16000;
        var backing = new float[inputStart + inputLength];
        Array.Fill(backing, -3.25f);
        for (int i = 0; i < inputLength; i++) backing[inputStart + i] = ((i * 37) % 101 - 50) / 50f;
        var before = (float[])backing.Clone();
        var expected = Wav.Resample(before.AsSpan(inputStart, inputLength).ToArray(), from, to);
        Wav.Resample(backing.AsSpan(inputStart, inputLength), from, to, backing);
        Assert.True(GC.TryStartNoGCRegion(1024 * 1024), "Could not reserve a no-GC region for the resampler allocation check.");
        long allocated;
        int written;
        try
        {
            long initial = GC.GetAllocatedBytesForCurrentThread();
            written = Wav.Resample(backing.AsSpan(inputStart, inputLength), from, to, backing);
            allocated = GC.GetAllocatedBytesForCurrentThread() - initial;
        }
        finally
        {
            GC.EndNoGCRegion();
        }
        Assert.Equal(expected.Length, written);
        Assert.Equal(0, allocated);
        Assert.Equal(expected, backing.AsSpan(0, written).ToArray());
        for (int i = written; i < backing.Length; i++) Assert.Equal(before[i], backing[i]);
    }

    [Fact]
    public void PolyphaseResamplingMatchesTheDirectWindowedSinc()
    {
        var random = new Random(7);
        foreach (var rate in new[] { 8000, 11025, 22050, 32000, 44100, 44101, 48000, 96000 })
        {
            var input = new float[rate + 37];
            for (var i = 0; i < input.Length; i++) input[i] = (float)(0.5 * Math.Sin(i * 0.013) + random.NextDouble() - 0.5);
            var expected = DirectSinc(input, rate, Wav.SampleRate);
            var actual = Wav.Resample(input, rate, Wav.SampleRate);
            Assert.Equal(expected.Length, actual.Length);
            for (var i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6f, $"{rate} Hz sample {i}: {expected[i]} vs {actual[i]}");
        }
        var pcm = new float[48000];
        var resampled = new float[Wav.ResampledLength(pcm.Length, 48000, Wav.SampleRate)];
        Wav.Resample(pcm, 48000, Wav.SampleRate, resampled);
        Assert.True(GC.TryStartNoGCRegion(1024 * 1024), "Could not reserve a no-GC region for the resampler allocation check.");
        long allocated;
        try
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            Wav.Resample(pcm, 48000, Wav.SampleRate, resampled);
            allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        }
        finally
        {
            GC.EndNoGCRegion();
        }
        Assert.Equal(0, allocated);
        Assert.Throws<ArgumentException>(() => Wav.Resample(pcm, 48000, Wav.SampleRate, new float[10]));
    }

    [Fact]
    public void MalformedWavHeadersAreRejectedAsInvalidData()
    {
        Assert.Equal(2, Wav.Decode(WavBytes(1, 1, 16000, 2)).Length);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(1, 0, 16000, 2)));
        Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(1, 1, 16000, 2, fmtLength: 8)));
        Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(1, 1, 16000, 0)));
        Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(1, 1, 0, 2)));
        Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(0xFFFE, 1, 16000, 2)));
        Assert.Throws<InvalidDataException>(() => Wav.Decode("RIFF0000WAVX"u8.ToArray()));
    }

    [Theory]
    [InlineData(6, 2, 2, 0)]
    [InlineData(6, 2, 2, 1)]
    [InlineData(6, 2, 2, 2)]
    [InlineData(3, 1, 2, 0)]
    [InlineData(3, 1, 2, 1)]
    [InlineData(3, 1, 2, 2)]
    [InlineData(1, 1, 5, 0)]
    [InlineData(1, 1, 5, 4)]
    [InlineData(1, 1, 5, 5)]
    [InlineData(0, 1, 2, 0)]
    [InlineData(0, 1, 2, 1)]
    [InlineData(0, 1, 2, 2)]
    public void UnsupportedFormatRejectsEvenWithoutACompleteFrame(ushort tag, ushort channels, ushort align, int bytes)
    {
        var error = Assert.Throws<InvalidDataException>(() => Wav.Decode(WavBytes(tag, channels, 16000, align, dataBytes: bytes)));
        Assert.Equal($"unsupported WAV format {tag}/{align / channels}", error.Message);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 2)]
    [InlineData(1, 3)]
    [InlineData(1, 4)]
    [InlineData(3, 4)]
    [InlineData(3, 8)]
    public void SupportedFormatsStillDecodeOnlyCompleteFrames(ushort tag, ushort width)
    {
        var align = (ushort)(width * 2);
        Assert.Empty(Wav.Decode(WavBytes(tag, 2, 16000, align, dataBytes: align - 1)));
        Assert.Empty(Wav.Decode(WavBytes(tag, 2, 48000, align, dataBytes: align - 1)));
        var one = Wav.Decode(WavBytes(tag, 2, 16000, align, dataBytes: align));
        Assert.Single(one);
        Assert.Equal(one, Wav.Decode(WavBytes(tag, 2, 16000, align, dataBytes: 2 * align - 1)));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(3, 1)]
    [InlineData(6, 0)]
    public void ExtensibleFormatValidationAlsoPrecedesPartialFrameHandling(ushort subtag, int accepted)
    {
        var bytes = WavBytes(0xFFFE, 2, 16000, 8, fmtLength: 40, dataBytes: 3);
        BitConverter.GetBytes(subtag).CopyTo(bytes, 44);
        if (accepted != 0) Assert.Empty(Wav.Decode(bytes));
        else Assert.Equal("unsupported WAV format 6/4", Assert.Throws<InvalidDataException>(() => Wav.Decode(bytes)).Message);
    }
}

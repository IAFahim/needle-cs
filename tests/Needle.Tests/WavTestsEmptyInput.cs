using System;
using System.Buffers.Binary;
using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class WavTestsEmptyInput
{
    [Theory]
    [InlineData(8000)]
    [InlineData(16000)]
    [InlineData(48000)]
    public void EmptyPcmEncodedByWavCanBeDecodedAtSupportedRates(int sampleRate)
    {
        var bytes = Wav.Encode(Array.Empty<float>(), sampleRate);
        Assert.Equal(44, bytes.Length);
        Assert.Equal(36u, BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(4, 4)));
        Assert.Equal((uint)sampleRate, BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(24, 4)));
        Assert.True(bytes.AsSpan(36, 4).SequenceEqual("data"u8));
        Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(40, 4)));
        Assert.Empty(Wav.Decode(bytes));
    }

    [Fact]
    public void NormalNonemptyPcmStillRoundTrips()
    {
        float[] input = { 0f, 0.5f, -0.5f };
        Assert.Equal(input, Wav.Decode(Wav.Encode(input, Wav.SampleRate)));
    }

    [Fact]
    public void MissingDataAndUnsupportedEmptyHeadersStillReject()
    {
        var bytes = Wav.Encode(Array.Empty<float>(), Wav.SampleRate);
        var missingData = bytes.AsSpan(0, 36).ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(missingData.AsSpan(4, 4), 28);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(missingData));

        var missingFmt = new byte[20];
        bytes.AsSpan(0, 12).CopyTo(missingFmt);
        bytes.AsSpan(36, 8).CopyTo(missingFmt.AsSpan(12));
        BinaryPrimitives.WriteUInt32LittleEndian(missingFmt.AsSpan(4, 4), 12);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(missingFmt));

        var badFormat = (byte[])bytes.Clone();
        BinaryPrimitives.WriteUInt16LittleEndian(badFormat.AsSpan(20, 2), 6);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(badFormat));

        var truncated = (byte[])bytes.Clone();
        BinaryPrimitives.WriteUInt32LittleEndian(truncated.AsSpan(40, 4), 2);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(truncated));

        var badRate = (byte[])bytes.Clone();
        BinaryPrimitives.WriteUInt32LittleEndian(badRate.AsSpan(24, 4), 0);
        Assert.Throws<InvalidDataException>(() => Wav.Decode(badRate));
    }
}

using System;
using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class PeelRecognizeCliTests
{
    readonly ITestOutputHelper output;

    public PeelRecognizeCliTests(ITestOutputHelper output) => this.output = output;

    static (int Exit, string Out, string Error) Cli(params string[] args)
    {
        string config = typeof(PeelRecognizeCliTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()!.Configuration;
        string dll = Path.Combine(Assets.Root, "src", "Needle.Cli", "bin", config, "net10.0", "needle.dll");
        Assert.True(File.Exists(dll), dll);
        var start = new ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet")
        { RedirectStandardOutput = true, RedirectStandardError = true };
        start.ArgumentList.Add(dll);
        foreach (string arg in args) start.ArgumentList.Add(arg);
        using var process = Process.Start(start)!;
        var output = process.StandardOutput.ReadToEndAsync();
        var error = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(60_000))
        {
            process.Kill(entireProcessTree: true);
            throw new TimeoutException("Experimental Peel CLI did not exit.");
        }
        return (process.ExitCode, output.GetAwaiter().GetResult(), error.GetAwaiter().GetResult());
    }

    [Fact]
    public void ExperimentalCommandRequiresBuildOptIn()
    {
        var help = Cli("peel-recognize", "--help");
#if NEEDLE_EXPERIMENTAL_PEEL_RECOGNITION
        Assert.Equal(0, help.Exit);
        Assert.Empty(help.Error);
        Assert.Contains("--pcm-f32le|--wav", help.Out);
        Assert.Contains("No downloads and no change to Whistle", help.Out);
        var missing = Cli("peel-recognize");
        Assert.Equal(2, missing.Exit);
        Assert.Empty(missing.Out);
#else
        Assert.Equal(2, help.Exit);
        Assert.Empty(help.Out);
        Assert.DoesNotContain("peel-recognize", help.Error);
#endif
    }

#if NEEDLE_EXPERIMENTAL_PEEL_RECOGNITION
    static Func<string, CancellationToken, float[]> AudioReader(string name)
    {
        string config = typeof(PeelRecognizeCliTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()!.Configuration;
        string dll = Path.Combine(Assets.Root, "src", "Needle.Cli", "bin", config, "net10.0", "needle.dll");
        var method = Assembly.LoadFrom(dll).GetType("Needle.Cli.PeelRecognize", true)!
            .GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)!;
        return method.CreateDelegate<Func<string, CancellationToken, float[]>>();
    }

    static readonly int[] SampleBits =
    [
        0, unchecked((int)0x80000000), 0x3f800000, unchecked((int)0xbf800000),
        0x3f000000, unchecked((int)0xbf000000), 1, unchecked((int)0x80000001), 0x3eaaaaab
    ];

    static void WriteRaw(string path, int count)
    {
        byte[] bytes = new byte[checked(count * sizeof(float))];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)), SampleBits[i % SampleBits.Length]);
        File.WriteAllBytes(path, bytes);
    }

    static void AssertRawBits(float[] pcm, int count)
    {
        Assert.Equal(count, pcm.Length);
        for (int i = 0; i < count; i++)
            Assert.Equal(SampleBits[i % SampleBits.Length], BitConverter.SingleToInt32Bits(pcm[i]));
    }

    [Theory]
    [InlineData(1360)]
    [InlineData(1361)]
    [InlineData(480000)]
    public void ValidRawPcmPreservesAllSampleBits(int count)
    {
        string path = Path.GetTempFileName();
        try
        {
            WriteRaw(path, count);
            AssertRawBits(AudioReader("ReadPcm")(path, default), count);
        }
        finally { File.Delete(path); }
    }

    static (float[] Pcm, long Bytes) MeasuredRaw(Func<string, CancellationToken, float[]> read, string path)
    {
        long start = GC.GetAllocatedBytesForCurrentThread();
        float[] pcm = read(path, default);
        return (pcm, GC.GetAllocatedBytesForCurrentThread() - start);
    }

    [Fact]
    public void ValidRawPcmAllocationGrowthMatchesOnlyReturnedSamples()
    {
        const int smallCount = 16384, largeCount = 32768;
        string smallPath = Path.GetTempFileName(), largePath = Path.GetTempFileName();
        try
        {
            WriteRaw(smallPath, smallCount);
            WriteRaw(largePath, largeCount);
            var read = AudioReader("ReadPcm");
            AssertRawBits(read(smallPath, default), smallCount);
            AssertRawBits(read(largePath, default), largeCount);
            _ = MeasuredRaw(read, smallPath);
            _ = MeasuredRaw(read, largePath);
            var smallFirst = MeasuredRaw(read, smallPath);
            var largeSecond = MeasuredRaw(read, largePath);
            var largeFirst = MeasuredRaw(read, largePath);
            var smallSecond = MeasuredRaw(read, smallPath);
            AssertRawBits(smallFirst.Pcm, smallCount);
            AssertRawBits(largeSecond.Pcm, largeCount);
            AssertRawBits(largeFirst.Pcm, largeCount);
            AssertRawBits(smallSecond.Pcm, smallCount);
            output.WriteLine($"Read allocation bytes: small={smallFirst.Bytes},{smallSecond.Bytes} large={largeSecond.Bytes},{largeFirst.Bytes}");
            long growth = (long)(largeCount - smallCount) * sizeof(float);
            Assert.Equal(growth, largeSecond.Bytes - smallFirst.Bytes);
            Assert.Equal(growth, largeFirst.Bytes - smallSecond.Bytes);
        }
        finally { File.Delete(smallPath); File.Delete(largePath); }
    }

    [Fact]
    public void ValidWavReadPreservesPcm16ScaleAndLength()
    {
        const int count = 1361;
        short[] values = [short.MinValue, short.MaxValue, -1, 0, 1, -16384, 16384];
        byte[] fmt = new byte[16];
        BinaryPrimitives.WriteUInt16LittleEndian(fmt, 1);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(4), 16000);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(8), 32000);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(12), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(14), 16);
        byte[] data = new byte[count * sizeof(short)];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(i * sizeof(short), sizeof(short)), values[i % values.Length]);
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, Riff([Chunk("fmt ", fmt), Chunk("data", data)]));
            var pcm = AudioReader("ReadWav")(path, default);
            Assert.Equal(count, pcm.Length);
            for (int i = 0; i < count; i++)
                Assert.Equal(BitConverter.SingleToInt32Bits(values[i % values.Length] / 32768f), BitConverter.SingleToInt32Bits(pcm[i]));
        }
        finally { File.Delete(path); }
    }

    static readonly short[] WavSampleValues =
    [
        short.MinValue, short.MaxValue, -32767, -1, 0, 1, -16384, 16384, 257, -257
    ];

    static byte[] CanonicalWav(int count, bool metadata = false)
    {
        byte[] fmt = new byte[16];
        BinaryPrimitives.WriteUInt16LittleEndian(fmt, 1);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(4), 16000);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(8), 32000);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(12), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(14), 16);
        byte[] data = new byte[checked(count * sizeof(short))];
        for (int i = 0; i < count; i++)
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(i * sizeof(short), sizeof(short)), WavSampleValues[i % WavSampleValues.Length]);
        byte[] f = Chunk("fmt ", fmt), d = Chunk("data", data);
        return metadata ? Riff([Chunk("JUNK", new byte[1]), f, Chunk("LIST", new byte[3]), d, Chunk("JUNK", new byte[5])]) : Riff([f, d]);
    }

    static void AssertWavBits(float[] pcm, int count)
    {
        Assert.Equal(count, pcm.Length);
        for (int i = 0; i < count; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(WavSampleValues[i % WavSampleValues.Length] / 32768f),
                BitConverter.SingleToInt32Bits(pcm[i]));
    }

    [Theory]
    [InlineData(1360, false)]
    [InlineData(1361, false)]
    [InlineData(32769, false)]
    [InlineData(480000, false)]
    [InlineData(1361, true)]
    [InlineData(480000, true)]
    public void CanonicalAndMetadataWavPreserveAllSampleBits(int count, bool metadata)
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, CanonicalWav(count, metadata));
            var read = AudioReader("ReadWav");
            AssertWavBits(read(path, default), count);
            Assert.Throws<OperationCanceledException>(() => read(path, new CancellationToken(true)));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void WavMetadataAndSampleBoundsAreBothAccepted()
    {
        const int count = 480000;
        byte[] canonical = CanonicalWav(count);
        byte[] wav = Riff([canonical[12..36], Chunk("JUNK", new byte[65528]), canonical[36..]]);
        Assert.Equal(44 + 2 * count + 65536, wav.Length);
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, wav);
            AssertWavBits(AudioReader("ReadWav")(path, default), count);
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WavAllocationGrowthDistinguishesCanonicalAndMetadataFallback(bool metadata)
    {
        const int smallCount = 16384, largeCount = 32768;
        string smallPath = Path.GetTempFileName(), largePath = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(smallPath, CanonicalWav(smallCount, metadata));
            File.WriteAllBytes(largePath, CanonicalWav(largeCount, metadata));
            var read = AudioReader("ReadWav");
            AssertWavBits(read(smallPath, default), smallCount);
            AssertWavBits(read(largePath, default), largeCount);
            _ = MeasuredRaw(read, smallPath);
            _ = MeasuredRaw(read, largePath);
            var smallFirst = MeasuredRaw(read, smallPath);
            var largeSecond = MeasuredRaw(read, largePath);
            var largeFirst = MeasuredRaw(read, largePath);
            var smallSecond = MeasuredRaw(read, smallPath);
            AssertWavBits(smallFirst.Pcm, smallCount);
            AssertWavBits(largeSecond.Pcm, largeCount);
            AssertWavBits(largeFirst.Pcm, largeCount);
            AssertWavBits(smallSecond.Pcm, smallCount);
            output.WriteLine($"WAV metadata={metadata}: small={smallFirst.Bytes},{smallSecond.Bytes} large={largeSecond.Bytes},{largeFirst.Bytes}");
            long growth = (long)(largeCount - smallCount) * (sizeof(float) + (metadata ? sizeof(short) : 0));
            Assert.Equal(growth, largeSecond.Bytes - smallFirst.Bytes);
            Assert.Equal(growth, largeFirst.Bytes - smallSecond.Bytes);
        }
        finally { File.Delete(smallPath); File.Delete(largePath); }
    }

    [Theory]
    [InlineData("empty-file", "Expected exact bounded RIFF/WAVE length.")]
    [InlineData("empty-pcm", "Normalized mono16k sample count outside supported bounds.")]
    [InlineData("too-few", "Normalized mono16k sample count outside supported bounds.")]
    [InlineData("too-many", "Normalized mono16k sample count outside supported bounds.")]
    [InlineData("byte-bound", "Audio file outside byte bound.")]
    [InlineData("wrong-riff-size", "Expected exact bounded RIFF/WAVE length.")]
    [InlineData("truncated-data", "Truncated WAV chunk.")]
    [InlineData("odd-pcm", "Incomplete PCM sample.")]
    [InlineData("trailing-unsupported", "Unsupported WAV ancillary chunk.")]
    [InlineData("trailing-missing-pad", "Missing WAV chunk padding.")]
    public void WavMalformedCanonicalAndTrailingDataKeepExactRejections(string kind, string message)
    {
        byte[] wav = CanonicalWav(kind == "empty-pcm" ? 0 : kind == "too-few" ? 1359 : kind == "too-many" ? 480001 : 1360);
        switch (kind)
        {
            case "empty-file": wav = Array.Empty<byte>(); break;
            case "byte-bound": wav = new byte[44 + 2 * 480000 + 65536 + 1]; break;
            case "wrong-riff-size": BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)wav.Length - 7); break;
            case "truncated-data": BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(40), (uint)wav.Length - 42); break;
            case "odd-pcm":
                wav = [.. wav, 0, 0];
                BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)wav.Length - 8);
                BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(40), (uint)wav.Length - 45);
                break;
            case "trailing-unsupported":
                wav = [.. wav, .. Chunk("abcd", new byte[2])];
                BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)wav.Length - 8);
                break;
            case "trailing-missing-pad":
                wav = [.. wav, .. Chunk("JUNK", new byte[1], false)];
                BinaryPrimitives.WriteUInt32LittleEndian(wav.AsSpan(4), (uint)wav.Length - 8);
                break;
        }
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, wav);
            var read = AudioReader("ReadWav");
            Assert.Equal(message, Assert.Throws<InvalidDataException>(() => read(path, default)).Message);
        }
        finally { File.Delete(path); }
    }

    delegate void AudioBufferReader(FileStream stream, Span<byte> buffer, CancellationToken cancellation);

    static AudioBufferReader BufferReader()
    {
        string config = typeof(PeelRecognizeCliTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()!.Configuration;
        string dll = Path.Combine(Assets.Root, "src", "Needle.Cli", "bin", config, "net10.0", "needle.dll");
        var method = Assembly.LoadFrom(dll).GetType("Needle.Cli.PeelRecognize", true)!
            .GetMethod("ReadBuffer", BindingFlags.Static | BindingFlags.NonPublic)!;
        return method.CreateDelegate<AudioBufferReader>();
    }

    sealed class AudioProbeStream : FileStream
    {
        readonly CancellationTokenSource cancellation;
        readonly int maximumReturned, cancelOnRead;
        readonly bool cancelAtEnd;
        public int ReadCalls { get; private set; }
        public int EndProbes { get; private set; }
        public int MaximumRequest { get; private set; }

        public AudioProbeStream(string path, CancellationTokenSource cancellation, int maximumReturned,
            int cancelOnRead = 0, bool cancelAtEnd = false)
            : base(path, FileMode.Open, FileAccess.Read, FileShare.Read)
        {
            this.cancellation = cancellation;
            this.maximumReturned = maximumReturned;
            this.cancelOnRead = cancelOnRead;
            this.cancelAtEnd = cancelAtEnd;
        }

        public override int Read(Span<byte> buffer)
        {
            ReadCalls++;
            MaximumRequest = Math.Max(MaximumRequest, buffer.Length);
            byte[] bytes = new byte[Math.Min(maximumReturned, buffer.Length)];
            int n = base.Read(bytes, 0, bytes.Length);
            bytes.AsSpan(0, n).CopyTo(buffer);
            if (ReadCalls == cancelOnRead) cancellation.Cancel();
            return n;
        }

        public override int ReadByte()
        {
            EndProbes++;
            byte[] one = new byte[1];
            int n = base.Read(one, 0, 1);
            if (cancelAtEnd) cancellation.Cancel();
            return n == 0 ? -1 : one[0];
        }
    }

    [Theory]
    [InlineData(5, 5, 5, 1, false, 1, 0)]
    [InlineData(5, 5, 3, 2, false, 2, 0)]
    [InlineData(5, 5, 2, 1, false, 1, 0)]
    [InlineData(0, 5, 5, 1, false, 1, 0)]
    [InlineData(5, 5, 5, 0, true, 1, 1)]
    [InlineData(6, 5, 5, 0, true, 1, 1)]
    [InlineData(0, 0, 5, -1, false, 0, 0)]
    public void AudioCancellationWinsAtReadAndEndCheckpoints(int fileBytes, int expectedBytes,
        int maximumReturned, int cancelOnRead, bool cancelAtEnd, int reads, int endProbes)
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, new byte[fileBytes]);
            using var cancellation = new CancellationTokenSource();
            using var stream = new AudioProbeStream(path, cancellation, maximumReturned, cancelOnRead, cancelAtEnd);
            var read = BufferReader();
            byte[] buffer = new byte[expectedBytes];
            if (cancelOnRead < 0) cancellation.Cancel();
            Assert.Equal(cancellation.Token, Assert.Throws<OperationCanceledException>(() =>
                read(stream, buffer, cancellation.Token)).CancellationToken);
            Assert.Equal(reads, stream.ReadCalls);
            Assert.Equal(endProbes, stream.EndProbes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void AudioBufferUsesBoundedPartialReadsAndPreservesBytes()
    {
        byte[] expected = Enumerable.Range(0, 140003).Select(i => unchecked((byte)(i * 37))).ToArray();
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, expected);
            using var cancellation = new CancellationTokenSource();
            using var stream = new AudioProbeStream(path, cancellation, 7111);
            byte[] actual = new byte[expected.Length];
            BufferReader()(stream, actual, cancellation.Token);
            Assert.Equal(expected, actual);
            Assert.Equal((expected.Length + 7110) / 7111, stream.ReadCalls);
            Assert.Equal(65536, stream.MaximumRequest);
            Assert.Equal(1, stream.EndProbes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void AudioBufferReadHandlesPartialReadAndDetectsTrailingByte()
    {
        var read = BufferReader();
        byte[] expected = [1, 2, 3, 4, 5];
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, expected);
            using (var stream = File.OpenRead(path))
            {
                byte[] actual = new byte[expected.Length];
                read(stream, actual, default);
                Assert.Equal(expected, actual);
            }
            using (var stream = File.OpenRead(path))
            {
                byte[] actual = new byte[expected.Length + 3];
                Assert.Equal("Truncated audio file.",
                    Assert.Throws<InvalidDataException>(() => read(stream, actual, default)).Message);
                Assert.Equal(expected, actual[..expected.Length]);
            }
            using (var stream = File.OpenRead(path))
            {
                byte[] actual = new byte[expected.Length - 1];
                Assert.Equal("Audio file length changed.",
                    Assert.Throws<InvalidDataException>(() => read(stream, actual, default)).Message);
            }
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void ValidCanonicalWavReachesLocalModelPrerequisite()
    {
        string directory = Path.Combine(Path.GetTempPath(), "peel-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audio = Path.Combine(directory, "input");
            File.WriteAllBytes(audio, CanonicalWav(1361));
            var result = Cli("peel-recognize", Path.Combine(directory, "missing-model"), audio, "--wav");
            Assert.Equal(1, result.Exit);
            Assert.Empty(result.Out);
            Assert.Contains("missing-model", result.Error);
            Assert.Contains("tokens.txt", result.Error);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void ValidRawPcmReachesLocalModelPrerequisite()
    {
        string directory = Path.Combine(Path.GetTempPath(), "peel-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audio = Path.Combine(directory, "input");
            WriteRaw(audio, 1361);
            var result = Cli("peel-recognize", Path.Combine(directory, "missing-model"), audio, "--pcm-f32le");
            Assert.Equal(1, result.Exit);
            Assert.Empty(result.Out);
            Assert.Contains("missing-model", result.Error);
            Assert.Contains("tokens.txt", result.Error);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Theory]
    [InlineData("zero")]
    [InlineData("short")]
    [InlineData("long")]
    [InlineData("odd")]
    [InlineData("nan")]
    [InlineData("positive-infinity")]
    [InlineData("negative-infinity")]
    [InlineData("above-one")]
    [InlineData("below-minus-one")]
    public void MalformedPcmFailsBeforeModelLoad(string mode)
    {
        byte[] bytes = new byte[1360 * 4];
        switch (mode)
        {
            case "zero": bytes = Array.Empty<byte>(); break;
            case "short": bytes = new byte[1359 * 4]; break;
            case "long": bytes = new byte[480001 * 4]; break;
            case "odd": bytes = new byte[1360 * 4 + 1]; break;
            default:
                float v = mode switch
                {
                    "nan" => float.NaN, "positive-infinity" => float.PositiveInfinity,
                    "negative-infinity" => float.NegativeInfinity,
                    "above-one" => 1.01f, "below-minus-one" => -1.01f,
                    _ => throw new ArgumentOutOfRangeException(nameof(mode))
                };
                BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(bytes.Length - 4), BitConverter.SingleToInt32Bits(v));
                break;
        }
        Reject(bytes, "--pcm-f32le");
    }

    [Theory]
    [InlineData("bad-riff")]
    [InlineData("wrong-rate")]
    [InlineData("stereo")]
    [InlineData("bad-align")]
    [InlineData("float-format")]
    [InlineData("duplicate-data")]
    [InlineData("data-before-fmt")]
    [InlineData("odd-samples")]
    [InlineData("unsupported-chunk")]
    [InlineData("missing-pad")]
    [InlineData("too-large-metadata")]
    [InlineData("too-many-chunks")]
    public void MalformedWavFailsBeforeModelLoad(string mode)
    {
        byte[] fmt = new byte[16];
        BinaryPrimitives.WriteUInt16LittleEndian(fmt, 1);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(2), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(4), 16000);
        BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(8), 32000);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(12), 2);
        BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(14), 16);
        switch (mode)
        {
            case "wrong-rate": BinaryPrimitives.WriteUInt32LittleEndian(fmt.AsSpan(4), 48000); break;
            case "stereo": BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(2), 2); break;
            case "bad-align": BinaryPrimitives.WriteUInt16LittleEndian(fmt.AsSpan(12), 4); break;
            case "float-format": BinaryPrimitives.WriteUInt16LittleEndian(fmt, 3); break;
        }
        byte[] f = Chunk("fmt ", fmt);
        byte[] d = Chunk("data", new byte[1360 * 2 + (mode == "odd-samples" ? 1 : 0)]);
        byte[][] chunks = mode switch
        {
            "duplicate-data" => [f, d, d],
            "data-before-fmt" => [d, f],
            "unsupported-chunk" => [f, Chunk("abcd", new byte[1]), d],
            "missing-pad" => [f, d, Chunk("JUNK", new byte[1], false)],
            "too-large-metadata" => [f, Chunk("LIST", new byte[65536]), d],
            "too-many-chunks" => [f, .. Enumerable.Repeat(Chunk("JUNK", Array.Empty<byte>()), 63), d],
            _ => [f, d],
        };
        byte[] wav = Riff(chunks);
        if (mode == "bad-riff") wav[0] = (byte)'X';
        Reject(wav, "--wav");
    }

    static byte[] Chunk(string kind, byte[] payload, bool pad = true)
    {
        byte[] chunk = new byte[8 + payload.Length + (pad ? payload.Length & 1 : 0)];
        Encoding.ASCII.GetBytes(kind).CopyTo(chunk, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(chunk.AsSpan(4), (uint)payload.Length);
        payload.CopyTo(chunk, 8);
        return chunk;
    }

    static byte[] Riff(byte[][] chunks)
    {
        byte[] result = new byte[12 + chunks.Sum(c => c.Length)];
        "RIFF"u8.CopyTo(result);
        BinaryPrimitives.WriteUInt32LittleEndian(result.AsSpan(4), (uint)result.Length - 8);
        "WAVE"u8.CopyTo(result.AsSpan(8));
        int offset = 12;
        foreach (byte[] chunk in chunks)
        {
            chunk.CopyTo(result, offset);
            offset += chunk.Length;
        }
        return result;
    }

    static void Reject(byte[] bytes, string format)
    {
        string directory = Path.Combine(Path.GetTempPath(), "peel-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string audio = Path.Combine(directory, "input");
            File.WriteAllBytes(audio, bytes);
            var result = Cli("peel-recognize", Path.Combine(directory, "missing-model"), audio, format);
            Assert.Equal(1, result.Exit);
            Assert.Empty(result.Out);
            Assert.Contains("InvalidDataException", result.Error);
            Assert.DoesNotContain("missing-model", result.Error);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }
#endif
}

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

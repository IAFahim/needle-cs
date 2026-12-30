using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using Needle.Cli;
using Needle.Experimental.Peel;
using Xunit;

namespace Needle.Tests;

public sealed class PeelCheckTests
{
    static byte[] V(ulong value)
    {
        var b = new List<byte>();
        while (value >= 128) { b.Add((byte)(value | 128)); value >>= 7; }
        b.Add((byte)value);
        return b.ToArray();
    }

    static byte[] C(params byte[][] fields) => fields.SelectMany(x => x).ToArray();
    static byte[] F0(int field, ulong value) => C(V((ulong)(field << 3)), V(value));
    static byte[] F2(int field, byte[] data) => C(V((ulong)(field << 3 | 2)), V((ulong)data.Length), data);

    static byte[] F5(int field, uint value)
    {
        byte[] b = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(b, value);
        return C(V((ulong)(field << 3 | 5)), b);
    }

    static byte[] F32(params float[] values)
    {
        byte[] bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; ++i)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4, 4), BitConverter.SingleToInt32Bits(values[i]));
        return bytes;
    }

    static byte[] I64(params ulong[] values)
    {
        byte[] bytes = new byte[values.Length * 8];
        for (int i = 0; i < values.Length; ++i)
            BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(i * 8, 8), values[i]);
        return bytes;
    }

    static byte[] Shape(params ulong[] dims) => C(dims.Select(d => F0(1, d)).ToArray());

    static byte[] Tensor(string name, int dtype, byte[] dims, params byte[][] payload) =>
        C(dims, F0(2, (ulong)dtype), F2(8, Encoding.UTF8.GetBytes(name)), C(payload));

    static byte[] Graph(params byte[][] tensors) => F2(7, C(tensors.Select(t => F2(5, t)).ToArray()));
    static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));
    static PeelPinnedModelTensors Read(byte[] model) => PeelPinnedModelTensors.ReadVerified(model, model.Length, Hash(model));

    [Fact]
    public void RawAndPackedInitializersPreserveBitsAndOwnTheirBytes()
    {
        byte[] model = Graph(
            Tensor("f", 1, Shape(3), F2(4, F32(1.5f, -0f)), F5(4, 0x7fc12345)),
            Tensor("q", 3, F2(1, C(V(2), V(3))), F2(5, C(V(127), V(unchecked((ulong)-128L)), V(0))),
                F0(5, 1), F2(5, C(V(unchecked((ulong)-1L)), V(42)))),
            Tensor("l", 7, Shape(3), F0(7, ulong.MaxValue), F2(7, C(V(0), V(0x8000000000000000UL)))),
            Tensor("r", 3, Shape(3), F2(9, new byte[] { 128, 0, 127 })),
            Tensor("lf", 7, Array.Empty<byte>(), F2(9, I64(2026))),
            Tensor("empty", 1, Shape(0), F2(9, Array.Empty<byte>())),
            Tensor("scalar", 1, Array.Empty<byte>(), F2(9, F32(3))),
            Tensor("z", 3, Shape(2), F2(5, new byte[] { 0, 0 })));
        var table = Read(model);
        Assert.Equal(8, table.Count);
        Assert.Equal(new[] { "empty", "f", "l", "lf", "q", "r", "scalar", "z" }, table.Names.OrderBy(s => s));
        var f = table.Require("f", PeelTensorType.Float, 3);
        var q = table.Require("q", PeelTensorType.Int8, 2, 3);
        var r = table.Require("r", PeelTensorType.Int8, 3);
        Assert.Equal(F32(1.5f, -0f).Concat(new byte[] { 0x45, 0x23, 0xc1, 0x7f }), f.Bytes.ToArray());
        Assert.Equal(new byte[] { 127, 128, 0, 1, 255, 42 }, q.Bytes.ToArray());
        Assert.Equal(new sbyte[] { 127, 1, -128, -1, 0, 42 }, q.CopyTransposedInt8());
        Assert.Equal(I64(ulong.MaxValue, 0, 0x8000000000000000UL), table.Require("l", PeelTensorType.Int64, 3).Bytes.ToArray());
        Assert.Equal(new byte[] { 128, 0, 127 }, r.Bytes.ToArray());
        Assert.Equal(I64(2026), table.Require("lf", PeelTensorType.Int64).Bytes.ToArray());
        Assert.Empty(table.Require("empty", PeelTensorType.Float, 0).Bytes.ToArray());
        Assert.Equal(3f, table.Require("scalar", PeelTensorType.Float).CopyFloats()[0]);
        table.RequireZero("z", 2);
        var copy = q.CopyTransposedInt8();
        copy[0] = 0;
        var floats = f.CopyFloats();
        floats[0] = 99;
        Array.Clear(model);
        Assert.Equal(127, q.Bytes[0]);
        Assert.Equal(1.5f, f.CopyFloats()[0]);
        Assert.Equal(128, r.Bytes[0]);
        Assert.Equal(3f, table.Require("scalar").CopyFloats()[0]);
        Assert.Throws<InvalidDataException>(() => table.Require("none"));
        Assert.Throws<InvalidDataException>(() => table.Require("q", PeelTensorType.Float, 2, 3));
        Assert.Throws<InvalidDataException>(() => table.Require("q", PeelTensorType.Int8, 6));
        Assert.Throws<InvalidDataException>(() => table.RequireZero("r", 3));
        Assert.Throws<InvalidDataException>(() => q.CopyFloats());
        Assert.Throws<InvalidDataException>(() => r.CopyTransposedInt8());
    }

    [Fact]
    public void ExactSizeAndHashAreRequiredBeforeParsing()
    {
        byte[] model = Graph(Tensor("x", 1, Shape(1), F2(9, F32(1))));
        Assert.Throws<InvalidDataException>(() => PeelPinnedModelTensors.ReadVerified(model, model.Length + 1, Hash(model)));
        Assert.Throws<InvalidDataException>(() => PeelPinnedModelTensors.ReadVerified(model, model.Length, new string('0', 64)));
        var damaged = (byte[])model.Clone();
        damaged[^1] ^= 1;
        Assert.Throws<InvalidDataException>(() => PeelPinnedModelTensors.ReadVerified(damaged, model.Length, Hash(model)));
    }

    public static IEnumerable<object[]> Malformed()
    {
        byte[] good = Tensor("x", 1, Shape(1), F2(9, F32(1)));
        byte[] model = Graph(good);
        var failures = new Dictionary<string, byte[]>
        {
            ["missing graph"] = F0(1, 7),
            ["empty graph"] = Graph(),
            ["duplicate graph"] = C(model, model),
            ["duplicate name"] = Graph(good, good),
            ["missing dtype"] = Graph(C(Shape(1), F2(8, new byte[] { 65 }), F2(9, F32(1)))),
            ["duplicate dtype"] = Graph(C(good, F0(2, 1))),
            ["duplicate raw"] = Graph(C(good, F2(9, F32(1)))),
            ["duplicate name field"] = Graph(C(good, F2(8, new byte[] { 65 }))),
            ["duplicate location"] = Graph(C(good, F0(14, 0), F0(14, 0))),
            ["external location"] = Graph(C(good, F0(14, 1))),
            ["external data"] = Graph(C(good, F2(13, Array.Empty<byte>()))),
            ["sparse graph"] = F2(7, C(F2(5, good), F2(15, Array.Empty<byte>()))),
            ["segmented tensor"] = Graph(C(good, F2(3, Array.Empty<byte>()))),
            ["raw and typed"] = Graph(C(good, F2(4, F32(1)))),
            ["mixed typed kinds"] = Graph(Tensor("x", 1, Shape(1), F2(4, F32(1)), F0(5, 0))),
            ["unsupported dtype"] = Graph(Tensor("x", 2, Shape(1), F2(9, new byte[] { 0 }))),
            ["unsupported payload"] = Graph(C(good, F2(6, new byte[] { 0 }))),
            ["negative dimension"] = Graph(Tensor("x", 1, Shape(ulong.MaxValue), F2(9, F32(1)))),
            ["overflow dimension"] = Graph(Tensor("x", 1, Shape(2147483648UL), F2(9, F32(1)))),
            ["overflow product"] = Graph(Tensor("x", 1, Shape(65536, 65536), F2(9, Array.Empty<byte>()))),
            ["rank bound"] = Graph(Tensor("x", 1, Shape(1, 1, 1, 1, 1, 1, 1, 1, 1), F2(9, F32(1)))),
            ["raw FP32 length"] = Graph(Tensor("x", 1, Shape(2), F2(9, F32(1)))),
            ["raw INT64 remainder"] = Graph(Tensor("x", 7, Shape(1), F2(9, new byte[9]))),
            ["typed FP32 malformed length"] = Graph(Tensor("x", 1, Shape(1), F2(4, new byte[3]))),
            ["typed FP32 short"] = Graph(Tensor("x", 1, Shape(2), F2(4, F32(1)))),
            ["typed FP32 surplus"] = Graph(Tensor("x", 1, Shape(1), F2(4, F32(1, 2)))),
            ["typed INT8 positive overflow"] = Graph(Tensor("x", 3, Shape(1), F0(5, 128))),
            ["typed INT8 negative overflow"] = Graph(Tensor("x", 3, Shape(1), F0(5, unchecked((ulong)-129L)))),
            ["typed INT8 count"] = Graph(Tensor("x", 3, Shape(2), F2(5, V(1)))),
            ["typed INT64 count"] = Graph(Tensor("x", 7, Shape(1), F2(7, C(V(1), V(2))))),
            ["missing payload"] = Graph(Tensor("x", 1, Shape(1))),
            ["empty name"] = Graph(Tensor("", 1, Shape(1), F2(9, F32(1)))),
            ["invalid UTF8 name"] = Graph(C(Shape(1), F0(2, 1), F2(8, new byte[] { 0xc0, 0xaf }), F2(9, F32(1)))),
            ["nul name"] = Graph(Tensor("a\0b", 1, Shape(1), F2(9, F32(1)))),
            ["wrong wire"] = Graph(C(good, F0(9, 0))),
            ["field number zero"] = Graph(C(good, new byte[] { 0, 0 })),
            ["unsupported wire"] = Graph(C(good, new byte[] { 0x43 })),
            ["varint overflow"] = Graph(Tensor("x", 3, Shape(1), F2(5, new byte[] { 255, 255, 255, 255, 255, 255, 255, 255, 255, 2 }))),
            ["noncanonical varint"] = Graph(Tensor("x", 3, Shape(1), F2(5, new byte[] { 128, 0 }))),
            ["nested varint crossing boundary"] = F2(7, C(F2(5, new byte[] { 0x10, 0x80 }), F2(5, good))),
            ["nested field crossing boundary"] = F2(7, C(F2(5, new byte[] { 0x4a, 0x05, 1 }), F2(5, good))),
            ["truncated graph"] = model[..^1],
            ["oversized length"] = new byte[] { 0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f },
            ["typed chunk bound"] = Graph(Tensor("x", 3, Shape(4097), C(Enumerable.Repeat(F0(5, 0), 4097).ToArray())))
        };
        foreach (var pair in failures) yield return new object[] { pair.Key, pair.Value };
    }

    [Theory]
    [MemberData(nameof(Malformed))]
    public void MalformedInitializerIsRejected(string label, byte[] bytes)
    {
        var failure = Assert.Throws<InvalidDataException>(() => Read(bytes));
        Assert.True(failure.Message.StartsWith("Invalid pinned Peel ONNX:", StringComparison.Ordinal), label);
    }

    [Fact]
    public void TokenIdsAndNamesAreCheckedWithoutBundledTokens()
    {
        string tokens = string.Join("\n", Enumerable.Range(0, 500).Select(i => $"own{i} {i}")) + "\n";
        Assert.Equal(500, PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens)));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens.Replace("own1 1\n", "own0 1\n"))));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens.Replace("own1 1\n", "own1 2\n"))));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens.Replace("own1 1\n", "own1 01\n"))));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens.Replace("own1 1\n", "own 1 1\n"))));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens.Replace("own499 499\n", ""))));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(Encoding.UTF8.GetBytes(tokens + "own500 500\n")));
        Assert.Throws<InvalidDataException>(() => PeelCheck.ValidateTokenBytes(new byte[] { 0xc0, 0xaf }));
    }

    static (int Exit, string Out, string Error) Cli(params string[] args)
    {
        string config = typeof(PeelCheckTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()!.Configuration;
        string cli = Path.Combine(Assets.Root, "src", "Needle.Cli", "bin", config, "net10.0", "needle.dll");
        Assert.True(File.Exists(cli), cli);
        string host = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet";
        var start = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        start.ArgumentList.Add(cli);
        foreach (string a in args) start.ArgumentList.Add(a);
        using var process = Process.Start(start)!;
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(60_000))
        {
            process.Kill(entireProcessTree: true);
            throw new TimeoutException("peel-check subprocess did not exit.");
        }
        return (process.ExitCode, stdout.GetAwaiter().GetResult(), stderr.GetAwaiter().GetResult());
    }

    [Fact]
    public void CliUsageAndMissingDirectoryFailWithoutSuccessfulReport()
    {
        var help = Cli("peel-check", "--help");
        Assert.Equal(0, help.Exit);
        Assert.Empty(help.Error);
        Assert.Contains(PeelCheck.Usage, help.Out);
        Assert.Contains("No downloads or inference.", help.Out);
        Assert.Equal(help, Cli("peel-check", "-h"));
        var usage = Cli("peel-check");
        Assert.Equal(2, usage.Exit);
        Assert.Empty(usage.Out);
        Assert.Contains(PeelCheck.Usage, usage.Error);
        var extra = Cli("peel-check", "unused", "--download");
        Assert.Equal(2, extra.Exit);
        Assert.Empty(extra.Out);
        string missing = Path.Combine(Path.GetTempPath(), "peel missing " + Guid.NewGuid().ToString("N"));
        var result = Cli("peel-check", missing);
        Assert.Equal(1, result.Exit);
        Assert.Empty(result.Out);
        Assert.Contains("needle:", result.Error);
    }

    [Fact]
    public void CliShortAndSameSizeWrongPinFailClosed()
    {
        string directory = Path.Combine(Path.GetTempPath(), "peel fake " + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string encoder = Path.Combine(directory, "encoder.int8.onnx");
            File.WriteAllBytes(encoder, new byte[] { 1 });
            var shortFile = Cli("peel-check", directory);
            Assert.Equal(1, shortFile.Exit);
            Assert.Empty(shortFile.Out);
            Assert.Contains("unexpected pinned model length", shortFile.Error);
            using (var stream = new FileStream(encoder, FileMode.Create, FileAccess.Write, FileShare.None))
                stream.SetLength(69_150_050);
            var wrong = Cli("peel-check", directory);
            Assert.Equal(1, wrong.Exit);
            Assert.Empty(wrong.Out);
            Assert.Contains("model SHA-256 mismatch", wrong.Error);
        }
        finally { Directory.Delete(directory, true); }
    }
}

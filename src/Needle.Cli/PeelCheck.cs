using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using Needle.Experimental.Peel;

namespace Needle.Cli;

internal static class PeelCheck
{
    internal const string Usage = "needle peel-check <local-71mb-dir>";
    internal const string Revision = "e0b0d515b74bdc63f7ca8dd63a95493038d35392";
    internal const string TokenSha = "a238b7a0fa67aa6be998ca13dd129d69c50639970583e32232dd149e5448210a";
    internal const int TokenBytes = 5180, TokenCount = 500;

    internal static int Help(TextWriter output)
    {
        output.WriteLine(Usage);
        output.WriteLine("Validate an explicitly installed pinned 71mb INT8 Peel model pack locally. No downloads or inference.");
        return 0;
    }

    internal static int Run(string directory, TextWriter output)
    {
        string encoder = Inspect(directory, PeelPinnedGraph.Encoder, "encoder.int8.onnx");
        string decoder = Inspect(directory, PeelPinnedGraph.Decoder, "decoder.int8.onnx");
        string joiner = Inspect(directory, PeelPinnedGraph.Joiner, "joiner.int8.onnx");
        int tokens = ReadPinnedTokens(directory).Length;
        output.WriteLine("Peel Listen 1 71mb INT8 pinned revision " + Revision);
        output.WriteLine(encoder);
        output.WriteLine(decoder);
        output.WriteLine(joiner);
        output.WriteLine(FormattableString.Invariant($"tokens.txt: {TokenBytes} bytes, {tokens} tokens, SHA-256 verified"));
        output.WriteLine("Local pack verified. No recognition or inference was run.");
        return 0;
    }

    private static string Inspect(string path, PeelPinnedGraph role, string name)
    {
        var tensors = PeelPinnedModelTensors.Open(role, path);
        long bytes = 0;
        int int8 = 0, fp32 = 0, int64 = 0;
        foreach (string n in tensors.Names)
        {
            var tensor = tensors.Require(n);
            bytes += tensor.Bytes.Length;
            switch (tensor.Type)
            {
                case PeelTensorType.Int8: int8++; break;
                case PeelTensorType.Float: fp32++; break;
                case PeelTensorType.Int64: int64++; break;
            }
        }
        return FormattableString.Invariant($"{name}: {tensors.Count} initializers ({fp32} FP32, {int8} INT8, {int64} INT64), {bytes} tensor bytes, SHA-256 verified");
    }

    internal static string[] ReadPinnedTokens(string directory)
    {
        string file = Path.Combine(directory, "tokens.txt");
        using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (stream.Length != TokenBytes) throw new InvalidDataException("Unexpected pinned tokens.txt length.");
        byte[] bytes = new byte[TokenBytes];
        stream.ReadExactly(bytes.AsSpan());
        if (stream.ReadByte() != -1) throw new InvalidDataException("Unexpected pinned tokens.txt length.");
        if (!Convert.ToHexString(SHA256.HashData(bytes)).Equals(TokenSha, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Pinned tokens.txt SHA-256 mismatch.");
        return ParseTokenBytes(bytes);
    }

    internal static int ValidateTokenBytes(ReadOnlySpan<byte> bytes) => ParseTokenBytes(bytes).Length;

    private static string[] ParseTokenBytes(ReadOnlySpan<byte> bytes)
    {
        string text;
        try { text = new UTF8Encoding(false, true).GetString(bytes); }
        catch (DecoderFallbackException) { throw new InvalidDataException("Invalid token UTF-8."); }
        using var reader = new StringReader(text);
        var names = new HashSet<string>(StringComparer.Ordinal);
        var tokens = new string[TokenCount];
        for (int i = 0; i < TokenCount; i++)
        {
            string? line = reader.ReadLine();
            if (line == null) throw new InvalidDataException("Too few tokens.");
            int split = line.LastIndexOf(' ');
            if (split <= 0 || !line.AsSpan(split + 1).SequenceEqual(i.ToString(CultureInfo.InvariantCulture).AsSpan()))
                throw new InvalidDataException("Unexpected token ID.");
            string token = line.Substring(0, split);
            if (token.IndexOf(' ') >= 0 || token.IndexOf('\0') >= 0 || !names.Add(token))
                throw new InvalidDataException("Invalid or duplicate token.");
            tokens[i] = token;
        }
        if (reader.ReadLine() != null) throw new InvalidDataException("Too many tokens.");
        return tokens;
    }
}

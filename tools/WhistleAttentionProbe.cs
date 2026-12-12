using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Needle;

using var model = Model.Open(args[0]);
var pcm = Wav.Read(args[1]);
using var whistle = new Whistle(model, int.Parse(args[2])) { BeamWidth = 1 };
unsafe
{
    if (!AvxVnni.IsSupported || !Simd.Wide || (void*)Kernels.Active.AttentionTile != null ||
        Environment.GetEnvironmentVariable("NEEDLE_NOVNNI") != null || whistle.BenchmarkHeadsPerGroup != 4)
        throw new InvalidOperationException("Expected AVX-VNNI with 512-bit support and four query heads per KV head.");
}

if (args[3] == "activation")
{
    MeasureActivation(model.Geometry.HadaN);
    return;
}

whistle.Transcribe(pcm, language: "en");
whistle.Transcribe(pcm, language: "en");
if (args[3] == "verify")
{
    using var stages = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    whistle.Observer = (_, values) => stages.AppendData(MemoryMarshal.AsBytes(values));
    var result = whistle.Transcribe(pcm, language: "en");
    var tiles = TileDigest(out var cases);
    Console.WriteLine($"{cases}\t{tiles}\t{Convert.ToHexString(stages.GetHashAndReset())}\t{string.Join(',', whistle.BenchmarkTokens)}\t{result.Text.ReplaceLineEndings(" ")}");
    return;
}

whistle.BenchmarkProfileAttention = args[3] == "profile";
whistle.BenchmarkAttentionTicks = 0;
whistle.BenchmarkMlpTicks = 0;
whistle.BenchmarkGateTicks = 0;
const int repetitions = 5;
var start = Stopwatch.GetTimestamp();
for (var i = 0; i < repetitions; i++) whistle.Transcribe(pcm, language: "en");
var totalTicks = Stopwatch.GetTimestamp() - start;
var scale = 1000.0 / Stopwatch.Frequency / repetitions;
Console.WriteLine($"{whistle.BenchmarkAttentionTicks * scale:F6}\t{whistle.BenchmarkMlpTicks * scale:F6}\t{whistle.BenchmarkGateTicks * scale:F6}\t{totalTicks * scale:F6}\t{Attention.BenchmarkValueTicks * scale:F6}\t{Attention.BenchmarkAccumulationTicks * scale:F6}\t{Attention.BenchmarkValueCalls / repetitions}\t{whistle.Frames}\t{string.Join(',', whistle.BenchmarkTokens)}");

static unsafe void MeasureActivation(int width)
{
    var permutation = new int[width];
    var source = new float[width];
    var scales = new float[width];
    var weights = new float[8];
    var condition = new float[width * 8];
    var bias = new float[width];
    var result = new float[width];
    var random = new Random(146);
    Array.Fill(weights, 0.125f);
    for (var i = 0; i < width; i++)
    {
        permutation[i] = i * 13 % width;
        source[i] = 12f * random.NextSingle() - 6f;
        scales[i] = random.NextSingle();
        bias[i] = random.NextSingle() - 0.5f;
    }
    for (var i = 0; i < condition.Length; i++) condition[i] = random.NextSingle() - 0.5f;
    const int repetitions = 50_000;
    long ticks;
    fixed (int* p = permutation)
    fixed (float* s = source, d = scales, w = weights, c = condition, b = bias, t = result)
    {
        for (var i = 0; i < 512; i++) HadamardMlp.PermuteModulateActivateRange(p, s, d, w, c, b, width, t, 0, width);
        var start = Stopwatch.GetTimestamp();
        for (var i = 0; i < repetitions; i++) HadamardMlp.PermuteModulateActivateRange(p, s, d, w, c, b, width, t, 0, width);
        ticks = Stopwatch.GetTimestamp() - start;
    }
    var nanoseconds = 1e9 * ticks / Stopwatch.Frequency / repetitions;
    Console.WriteLine($"{nanoseconds:F3}\t{width}\t{Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(result.AsSpan())))}");
}

static unsafe string TileDigest(out int cases)
{
    const int positions = 81;
    const int keyStride = 99;
    const int valueStride = 133;
    const int scaleStride = 3;
    const int probabilityStride = positions + 4;
    var queries = new sbyte[Attention.MaxTileHeads * 48];
    var keys = new sbyte[positions * keyStride];
    var values = new sbyte[positions * valueStride];
    var queryScales = new float[Attention.MaxTileHeads];
    var keyScales = new float[positions * scaleStride];
    var valueScales = new float[positions * scaleStride];
    var scores = new float[Attention.ScoreFloats(positions)];
    var output = new float[Attention.PartialFloats];
    var probabilities = new float[Attention.MaxTileHeads * probabilityStride];
    var guard = BitConverter.Int32BitsToSingle(0x7FC0A2A2);
    var random = new Random(146);
    using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    cases = 0;
    fixed (sbyte* q = queries, k = keys, v = values)
    fixed (float* qs = queryScales, ks = keyScales, vs = valueScales, s = scores, o = output, p = probabilities)
    {
        for (var heads = 1; heads <= Attention.MaxTileHeads; heads++)
        foreach (var (first, count) in new[] { (0, 1), (11, 2), (13, 3), (8, 4), (1, 17), (21, 32), (0, 57), (15, 66), (0, 81) })
        foreach (var partial in new[] { false, true })
        foreach (var capture in new[] { false, true })
        {
            random.NextBytes(MemoryMarshal.AsBytes(queries.AsSpan()));
            random.NextBytes(MemoryMarshal.AsBytes(keys.AsSpan()));
            random.NextBytes(MemoryMarshal.AsBytes(values.AsSpan()));
            for (var i = 0; i < queryScales.Length; i++) queryScales[i] = 0.03f * random.NextSingle();
            for (var i = 0; i < keyScales.Length; i++) keyScales[i] = 0.08f * random.NextSingle();
            for (var i = 0; i < valueScales.Length; i++) valueScales[i] = 0.06f * random.NextSingle();
            Array.Fill(output, guard);
            Array.Fill(probabilities, guard);
            var tile = new AttentionTile
            {
                Queries = q, QueryScales = qs, Heads = heads, Keys = k + 48, KeyScales = ks + 1,
                Values = v + 64, ValueScales = vs + 1, KeyStride = keyStride, ValueStride = valueStride,
                ScaleStride = scaleStride, First = first, Count = count, Scores = s, Output = o,
                Probabilities = capture ? p : null, ProbabilityStride = probabilityStride,
                Peaks = partial ? o + Attention.MaxTileHeads * 64 : null,
                Sums = partial ? o + Attention.MaxTileHeads * 64 + 8 : null,
            };
            Attention.GroupVnni(tile);
            hash.AppendData(MemoryMarshal.AsBytes(output.AsSpan()));
            hash.AppendData(MemoryMarshal.AsBytes(probabilities.AsSpan()));
            cases++;
        }
    }
    return Convert.ToHexString(hash.GetHashAndReset());
}

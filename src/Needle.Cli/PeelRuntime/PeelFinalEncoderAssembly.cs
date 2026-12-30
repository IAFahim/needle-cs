using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelFinalEncoderAssembly
{
    internal const int LowWidth = 256;
    internal const int MidWidth = 384;
    internal const int Width = 512;
    internal const int ScratchPayloadBytes = Width;
    private readonly float[] combineScale, downWeights, weightScale, bias;
    private readonly sbyte[] weight;
    private readonly int[] weightSum;
    internal int ParameterPayloadBytes => checked(weight.Length +
        sizeof(float) * (combineScale.Length + downWeights.Length + weightScale.Length + bias.Length));
    internal int IntegerSumPayloadBytes => checked(weightSum.Length * sizeof(int));

    private PeelFinalEncoderAssembly(float[] combineScale, float[] downWeights, sbyte[] weight, float[] weightScale, float[] bias)
    {
        this.combineScale = combineScale;
        this.downWeights = downWeights;
        this.weight = weight;
        this.weightScale = weightScale;
        this.bias = bias;
        weightSum = new int[Width];
        for (int j = 0; j < Width; j++)
        {
            if (weightScale[j] <= 0f) throw new InvalidDataException("Invalid final projection scale.");
            for (int k = 0; k < Width; k++)
            {
                int w = weight[j * Width + k];
                if (w == -128) throw new InvalidDataException("Unexpected final projection weight.");
                weightSum[j] += w;
            }
        }
    }

    internal static PeelFinalEncoderAssembly Load(string directory)
    {
        var combine = Floats(directory, "final-combine-scale.f32", LowWidth, "764075aad8ac24b0846ac8b4f4f394a78f9ea1d58b4bc37febc1d6d7b161e431");
        var down = Floats(directory, "final-downsample-weights.f32", 2, "f4c1fec577eaf68e3c1f3e8abb656ea7134abe9d8a1177f1055e7fb44fce9a36");
        var raw = Read(directory, "final-projection-input-major.i8", Width * Width, "06bb853197c16ba1d6b0fb35e9d556916df802d5f2cb70b57c40878fd30b9ccc");
        var scales = Floats(directory, "final-projection-scales.f32", Width, "0a5a1a2f718e6fc78a433114fb885bff29c442b76eee328824347817af1e4e9a");
        var zero = Read(directory, "final-projection-zero.i8", Width, "076a27c79e5ace2a3d47f9dd2e83e4ff6ea8872b3c2218f66c92b89b55f36560");
        var b = Floats(directory, "final-projection-bias.f32", Width, "4ceefa1e0fd0bc8b468081e97b2f58cdf1176b748d4a65fadad73d1dcaafd1db");
        foreach (byte z in zero) if (z != 0) throw new InvalidDataException("Nonzero final projection weight zero point.");
        var w = new sbyte[raw.Length];
        for (int j = 0; j < Width; j++)
            for (int k = 0; k < Width; k++)
                w[j * Width + k] = unchecked((sbyte)raw[k * Width + j]);
        return new PeelFinalEncoderAssembly(combine, down, w, scales, b);
    }

    private static byte[] Read(string dir, string name, int count, string sha)
    {
        var raw = File.ReadAllBytes(Path.Combine(dir, name));
        if (raw.Length != count || !Convert.ToHexString(SHA256.HashData(raw)).Equals(sha, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned final encoder tensor " + name);
        return raw;
    }

    private static float[] Floats(string dir, string name, int count, string sha)
    {
        var raw = Read(dir, name, checked(count * sizeof(float)), sha);
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i * sizeof(float), sizeof(float))));
            if (!float.IsFinite(values[i])) throw new InvalidDataException("Nonfinite final encoder tensor.");
        }
        return values;
    }

    internal static int OutputFrames(int time)
    {
        if (time < 1) throw new ArgumentOutOfRangeException(nameof(time));
        return time / 2 + (time & 1);
    }

    internal static int WorkspaceElements(int time, int batch)
    {
        if (batch < 1) throw new ArgumentOutOfRangeException(nameof(batch));
        return checked(OutputFrames(time) * batch * Width);
    }

    private static void CheckFinite(ReadOnlySpan<float> a)
    {
        foreach (float x in a)
            if (!float.IsFinite(x) || x < -32768f || x > 32768f)
                throw new ArgumentException("Final encoder features must be finite and bounded.");
    }

    private static void CheckDisjoint(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        if (a.Overlaps(b)) throw new ArgumentException("Final encoder destinations must be disjoint from inputs and each other.");
    }

    private static void CheckOutput(ReadOnlySpan<byte> output, ReadOnlySpan<float> terminal, ReadOnlySpan<float> crop,
        ReadOnlySpan<float> stage4, ReadOnlySpan<float> stage3, ReadOnlySpan<long> lens)
    {
        CheckDisjoint(output, MemoryMarshal.AsBytes(terminal));
        CheckDisjoint(output, MemoryMarshal.AsBytes(crop));
        CheckDisjoint(output, MemoryMarshal.AsBytes(stage4));
        CheckDisjoint(output, MemoryMarshal.AsBytes(stage3));
        CheckDisjoint(output, MemoryMarshal.AsBytes(lens));
    }

    private float Join(ReadOnlySpan<float> terminal, ReadOnlySpan<float> crop,
        ReadOnlySpan<float> stage4, ReadOnlySpan<float> stage3, int row, int terminalRow, int k)
    {
        if (k < LowWidth)
        {
            float original = crop[row * LowWidth + k];
            float delta = terminal[terminalRow * LowWidth + k] - original;
            float scaled = delta * combineScale[k];
            return original + scaled;
        }
        return k < MidWidth ? stage4[row * MidWidth + k] : stage3[row * Width + k];
    }

    private float Assemble(ReadOnlySpan<float> terminal, ReadOnlySpan<float> crop,
        ReadOnlySpan<float> stage4, ReadOnlySpan<float> stage3, int time, int batch, int b, int t, int k)
    {
        int u0 = 2 * t, u1 = Math.Min(time - 1, u0 + 1);
        int r0 = u0 * batch + b, r1 = u1 * batch + b, r = t * batch + b;
        float a = Join(terminal, crop, stage4, stage3, r0, r, k);
        float z = Join(terminal, crop, stage4, stage3, r1, r, k);
        float p0 = a * downWeights[0];
        float p1 = z * downWeights[1];
        return p0 + p1;
    }

    internal (float Scale, int Zero) Run(ReadOnlySpan<float> terminal, ReadOnlySpan<float> crop,
        ReadOnlySpan<float> stage4, ReadOnlySpan<float> stage3, ReadOnlySpan<long> lens,
        int time, int batch, Span<float> output, Span<long> outputLens, PeelDotProfile profile,
        Span<float> workspace = default, Span<float> raw = default, Span<byte> quantized = default)
    {
        if (profile != PeelDotProfile.LegacySaturatingPairs && profile != PeelDotProfile.ExactInt32)
            throw new ArgumentOutOfRangeException(nameof(profile));
        int qFrames = OutputFrames(time), n = WorkspaceElements(time, batch), sourceRows = checked(time * batch);
        if (terminal.Length != checked(qFrames * batch * LowWidth) || crop.Length != checked(sourceRows * LowWidth) ||
            stage4.Length != checked(sourceRows * MidWidth) || stage3.Length != checked(sourceRows * Width) ||
            lens.Length != batch || output.Length != n || outputLens.Length != batch ||
            (!workspace.IsEmpty && workspace.Length != n) || (!raw.IsEmpty && raw.Length != n) ||
            (!quantized.IsEmpty && quantized.Length != n))
            throw new ArgumentException("Invalid final encoder shapes.");
        var o = MemoryMarshal.AsBytes(output);
        var l = MemoryMarshal.AsBytes(outputLens);
        var w = MemoryMarshal.AsBytes(workspace);
        var r = MemoryMarshal.AsBytes(raw);
        CheckOutput(o, terminal, crop, stage4, stage3, lens);
        CheckOutput(l, terminal, crop, stage4, stage3, lens);
        CheckOutput(w, terminal, crop, stage4, stage3, lens);
        CheckOutput(r, terminal, crop, stage4, stage3, lens);
        CheckOutput(quantized, terminal, crop, stage4, stage3, lens);
        CheckDisjoint(o, l); CheckDisjoint(o, w); CheckDisjoint(o, r); CheckDisjoint(o, quantized);
        CheckDisjoint(l, w); CheckDisjoint(l, r); CheckDisjoint(l, quantized);
        CheckDisjoint(w, r); CheckDisjoint(w, quantized); CheckDisjoint(r, quantized);
        CheckFinite(terminal); CheckFinite(crop); CheckFinite(stage4); CheckFinite(stage3);
        foreach (long len in lens) if (len < 0 || len > time) throw new ArgumentException("Invalid final encoder valid length.");

        float lo = 0f, hi = 0f;
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < qFrames; t++)
                for (int k = 0; k < Width; k++)
                {
                    float v = Assemble(terminal, crop, stage4, stage3, time, batch, b, t, k);
                    int at = (b * qFrames + t) * Width + k;
                    if (!workspace.IsEmpty) workspace[at] = v;
                    lo = MathF.Min(lo, v); hi = MathF.Max(hi, v);
                }
        float scale = lo == hi ? 1f : (hi - lo) / 255f;
        if (scale <= 0f || !float.IsFinite(scale)) throw new ArithmeticException("Invalid final encoder quantization scale.");
        int zero = (int)Math.Clamp(MathF.Round(-lo / scale, MidpointRounding.ToEven), 0f, 255f);
        bool legacy = profile == PeelDotProfile.LegacySaturatingPairs;
        Span<byte> q = stackalloc byte[Width];

        for (int b = 0; b < batch; b++)
            for (int t = 0; t < qFrames; t++)
            {
                int at = (b * qFrames + t) * Width;
                for (int k = 0; k < Width; k++)
                {
                    float v = workspace.IsEmpty ? Assemble(terminal, crop, stage4, stage3, time, batch, b, t, k) : workspace[at + k];
                    q[k] = (byte)Math.Clamp(MathF.Round(v / scale, MidpointRounding.ToEven) + zero, 0f, 255f);
                }
                if (!quantized.IsEmpty) q.CopyTo(quantized.Slice(at, Width));
                for (int j = 0; j < Width; j++)
                {
                    int sum = 0, wb = j * Width;
                    for (int k = 0; k < Width; k += 2)
                    {
                        int pair = q[k] * weight[wb + k] + q[k + 1] * weight[wb + k + 1];
                        sum += legacy ? Math.Clamp(pair, short.MinValue, short.MaxValue) : pair;
                    }
                    sum -= zero * weightSum[j];
                    float v = (float)sum * (scale * weightScale[j]);
                    if (!raw.IsEmpty) raw[at + j] = v;
                    output[at + j] = v + bias[j];
                }
            }
        for (int b = 0; b < batch; b++) outputLens[b] = (lens[b] + 1) / 2;
        return (scale, zero);
    }
}

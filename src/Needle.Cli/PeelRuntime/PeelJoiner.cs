using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelDotProfile { ExactInt32, LegacySaturatingPairs }
internal enum PeelDotBackend { Automatic, Scalar, Avx2 }

internal sealed class PeelJoiner
{
    internal const int Width = 512, Vocabulary = 500, MaxRows = 4;
    private readonly sbyte[] weights;
    private readonly float[] scales, bias;
    private readonly int[] weightSum;

    private PeelJoiner(sbyte[] weights, float[] scales, float[] bias)
    {
        this.weights = weights;
        this.scales = scales;
        this.bias = bias;
        weightSum = new int[Vocabulary];
        for (int j = 0; j < Vocabulary; ++j)
        {
            if (!float.IsFinite(scales[j]) || scales[j] <= 0 || !float.IsFinite(bias[j]))
                throw new InvalidDataException("Invalid joiner scale or bias.");
            int sum = 0;
            for (int k = 0; k < Width; ++k)
            {
                int w = weights[j * Width + k];
                if (w == -128) throw new InvalidDataException("Unexpected int8 weight.");
                sum += w;
            }
            weightSum[j] = sum;
        }
    }


    internal static PeelJoiner LoadPinned(PeelPinnedModelTensors model)
    {
        model.RequireZero("a.weight_Transposed_zero_point", Vocabulary);
        var w = model.Require("a.weight_Transposed_quantized", PeelTensorType.Int8, Width, Vocabulary).CopyTransposedInt8();
        var s = model.Require("a.weight_Transposed_scale", PeelTensorType.Float, Vocabulary).CopyFloats();
        var b = model.Require("a.bias", PeelTensorType.Float, Vocabulary).CopyFloats();
        return new PeelJoiner(w, s, b);
    }

    internal static PeelJoiner Load(string directory)
    {
        byte[] bytes = ReadExact(directory, "joiner-weights.i8", Width * Vocabulary,
            "9f977215842612ddbbb0f8618493ab31483d7853efcc64c4f4569c6df3829393");
        var w = new sbyte[bytes.Length];
        Buffer.BlockCopy(bytes, 0, w, 0, bytes.Length);
        float[] s = ReadFloats(directory, "joiner-scales.f32",
            "0aef481b5b357bc29d46a8417cb9a3ea0066cf411fad2d11c00454c32fbecc71");
        float[] b = ReadFloats(directory, "joiner-bias.f32",
            "3e80c32faa2858bdfca527a9ce373ea20e71c04902b73953ec03904a15795cc5");
        return new PeelJoiner(w, s, b);
    }

    private static byte[] ReadExact(string directory, string file, int count, string sha)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(directory, file));
        if (bytes.Length != count || !Convert.ToHexString(SHA256.HashData(bytes)).Equals(sha, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned joiner tensor identity: " + file);
        return bytes;
    }
    private static float[] ReadFloats(string directory, string file, string sha)
    {
        byte[] bytes = ReadExact(directory, file, Vocabulary * sizeof(float), sha);
        var result = new float[Vocabulary];
        for (int i = 0; i < result.Length; ++i)
            result[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * 4, 4)));
        return result;
    }

    internal sealed class Session
    {
        private readonly PeelJoiner model;
        private readonly float[] activated = new float[MaxRows * Width];
        private readonly byte[] quantized = new byte[MaxRows * Width];
        internal Session(PeelJoiner model) => this.model = model ?? throw new ArgumentNullException(nameof(model));

        internal void Run(ReadOnlySpan<float> encoder, ReadOnlySpan<float> decoder, Span<float> logits,
            int rows, PeelDotProfile profile, PeelDotBackend backend = PeelDotBackend.Automatic)
        {
            if (rows < 1 || rows > MaxRows || encoder.Length != rows * Width ||
                decoder.Length != rows * Width || logits.Length != rows * Vocabulary)
                throw new ArgumentException("Invalid joiner shape.");
            if (profile != PeelDotProfile.ExactInt32 && profile != PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));
            bool saturating = profile == PeelDotProfile.LegacySaturatingPairs;
            bool useAvx2 = backend switch
            {
                PeelDotBackend.Automatic => saturating && Avx2.IsSupported,
                PeelDotBackend.Scalar => false,
                PeelDotBackend.Avx2 when !saturating =>
                    throw new ArgumentException("AVX2 supports the legacy pair-saturating profile only.", nameof(backend)),
                PeelDotBackend.Avx2 when !Avx2.IsSupported =>
                    throw new PlatformNotSupportedException("This CPU or runtime does not enable AVX2."),
                PeelDotBackend.Avx2 => true,
                _ => throw new ArgumentOutOfRangeException(nameof(backend))
            };
            int count = rows * Width;
            float low = 0f, high = 0f;
            for (int i = 0; i < count; ++i)
            {
                float sum = encoder[i] + decoder[i];
                if (!float.IsFinite(sum)) throw new ArgumentException("Nonfinite joiner input.");
                float value = saturating ? ReferenceTanh(sum) : MathF.Tanh(sum);
                activated[i] = value;
                low = MathF.Min(low, value);
                high = MathF.Max(high, value);
            }
            float scale = low == high ? 1f : (high - low) / 255f;
            if (scale <= 0f || !float.IsFinite(scale)) throw new ArgumentException("Unrepresentable dynamic range.");
            int zero = (int)Math.Clamp(MathF.Round(-low / scale, MidpointRounding.ToEven), 0f, 255f);
            for (int i = 0; i < count; ++i)
                quantized[i] = (byte)Math.Clamp(MathF.Round(activated[i] / scale, MidpointRounding.ToEven) + zero, 0f, 255f);

            for (int r = 0; r < rows; ++r)
            {
                int qBase = r * Width;
                for (int j = 0; j < Vocabulary; ++j)
                {
                    int wBase = j * Width;
                    int sum = useAvx2
                        ? DotLegacyAvx2(ref quantized[qBase], ref model.weights[wBase])
                        : DotScalar(quantized, qBase, model.weights, wBase, saturating);
                    sum -= zero * model.weightSum[j];
                    logits[r * Vocabulary + j] = (float)sum * (scale * model.scales[j]) + model.bias[j];
                }
            }
        }

        private static float ReferenceTanh(float value)
        {
            float x = Math.Clamp(value, -9f, 9f);
            float z = x * x;
            float p = MathF.FusedMultiplyAdd(z, -2.76076847742355e-16f, 2.00018790482477e-13f);
            p = MathF.FusedMultiplyAdd(p, z, -8.60467152213735e-11f);
            p = MathF.FusedMultiplyAdd(p, z, 5.12229709037114e-08f);
            p = MathF.FusedMultiplyAdd(p, z, 1.48572235717979e-05f);
            p = MathF.FusedMultiplyAdd(p, z, 6.37261928875436e-04f);
            p = MathF.FusedMultiplyAdd(p, z, 4.89352455891786e-03f);
            float q = MathF.FusedMultiplyAdd(z, 1.19825839466702e-06f, 1.18534705686654e-04f);
            q = MathF.FusedMultiplyAdd(q, z, 2.26843463243900e-03f);
            q = MathF.FusedMultiplyAdd(q, z, 4.89352518554385e-03f);
            return (p * x) / q;
        }

        private static int DotScalar(byte[] q, int qBase, sbyte[] weights, int wBase, bool saturating)
        {
            int sum = 0;
            for (int k = 0; k < Width; k += 2)
            {
                int pair = q[qBase + k] * weights[wBase + k]
                    + q[qBase + k + 1] * weights[wBase + k + 1];
                sum += saturating ? Math.Clamp(pair, short.MinValue, short.MaxValue) : pair;
            }
            return sum;
        }

        private static int DotLegacyAvx2(ref byte q, ref sbyte weights)
        {
            var ones = Vector256.Create((short)1);
            var a = Vector256<int>.Zero;
            var b = Vector256<int>.Zero;
            for (int k = 0; k < Width; k += 64)
            {
                var first = Avx2.MultiplyAddAdjacent(
                    Vector256.LoadUnsafe(ref q, (nuint)k), Vector256.LoadUnsafe(ref weights, (nuint)k));
                var second = Avx2.MultiplyAddAdjacent(
                    Vector256.LoadUnsafe(ref q, (nuint)(k + 32)), Vector256.LoadUnsafe(ref weights, (nuint)(k + 32)));
                a = Avx2.Add(a, Avx2.MultiplyAddAdjacent(first, ones));
                b = Avx2.Add(b, Avx2.MultiplyAddAdjacent(second, ones));
            }
            return Vector256.Sum(Avx2.Add(a, b));
        }
    }
}

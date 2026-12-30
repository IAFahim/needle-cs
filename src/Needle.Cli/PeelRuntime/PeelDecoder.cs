using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelDecoderMath { Portable, OrtCpu1232X64 }

internal sealed class PeelDecoder
{
    internal const int Context = 3, Width = 512, Vocabulary = 500, MaxRows = 4;
    private readonly float[] embedding, convolution, scales, bias;
    private readonly sbyte[] weights;

    private PeelDecoder(float[] embedding, float[] convolution, sbyte[] weights, float[] scales, float[] bias)
    {
        this.embedding = embedding;
        this.convolution = convolution;
        this.weights = weights;
        this.scales = scales;
        this.bias = bias;
        foreach (float value in embedding)
            if (!float.IsFinite(value)) throw new InvalidDataException("Nonfinite embedding.");
        foreach (float value in convolution)
            if (!float.IsFinite(value)) throw new InvalidDataException("Nonfinite convolution.");
        foreach (sbyte value in weights)
            if (value == -128) throw new InvalidDataException("Unexpected projection weight.");
        for (int i = 0; i < Width; ++i)
            if (!float.IsFinite(scales[i]) || scales[i] <= 0 || !float.IsFinite(bias[i]))
                throw new InvalidDataException("Invalid decoder projection scale or bias.");
    }


    internal static PeelDecoder LoadPinned(PeelPinnedModelTensors model)
    {
        model.RequireZero("b.weight_Transposed_zero_point", Width);
        var e = model.Require("a.embedding.weight", PeelTensorType.Float, Vocabulary, Width).CopyFloats();
        var c = model.Require("a.conv.weight", PeelTensorType.Float, Width, 4, Context).CopyFloats();
        var w = model.Require("b.weight_Transposed_quantized", PeelTensorType.Int8, Width, Width).CopyTransposedInt8();
        var s = model.Require("b.weight_Transposed_scale", PeelTensorType.Float, Width).CopyFloats();
        var b = model.Require("b.bias", PeelTensorType.Float, Width).CopyFloats();
        return new PeelDecoder(e, c, w, s, b);
    }

    internal static PeelDecoder Load(string directory)
    {
        float[] e = ReadFloats(directory, "decoder-embedding.f32", Vocabulary * Width,
            "d5bbf01d6526e12db79dc72f9eb0c48aa9a7aa4d850b3749df0d72a51d306733");
        float[] c = ReadFloats(directory, "decoder-conv.f32", Width * 4 * Context,
            "b7a6f636be9ca5a69bdf1300491406effbbb0039a4de8ebe90358d0018771065");
        byte[] raw = ReadExact(directory, "decoder-weights.i8", Width * Width,
            "5aa81956b194dda32058ecd147c07a5b71c036b0d51b6bda8ae76252b9837fae");
        var w = new sbyte[raw.Length];
        Buffer.BlockCopy(raw, 0, w, 0, raw.Length);
        float[] s = ReadFloats(directory, "decoder-scales.f32", Width,
            "6aa9a1a5d2c9a6792c013e22adb6e33f1cde83ec9a914eb255751492649eb473");
        float[] b = ReadFloats(directory, "decoder-bias.f32", Width,
            "d7a145d2a1e317fc1483a0849aece040e079f86cd07fdb7331f1148a2cc0be67");
        return new PeelDecoder(e, c, w, s, b);
    }

    private static byte[] ReadExact(string directory, string file, int count, string sha)
    {
        byte[] data = File.ReadAllBytes(Path.Combine(directory, file));
        if (data.Length != count || !Convert.ToHexString(SHA256.HashData(data)).Equals(sha, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned decoder tensor identity: " + file);
        return data;
    }
    private static float[] ReadFloats(string directory, string file, int count, string sha)
    {
        byte[] data = ReadExact(directory, file, count * sizeof(float), sha);
        var result = new float[count];
        for (int i = 0; i < count; ++i)
            result[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i * 4, 4)));
        return result;
    }

    private static float ReferenceProduct(float[] embedding,float[] convolution,ReadOnlySpan<long> tokens,int tokenBase,int groupBase,int wBase,int k)
    {
        int c=k/Context,t=k%Context;
        long token=tokens[tokenBase+t];
        float x=token<0?embedding[groupBase+c]*0f:embedding[(int)token*Width+groupBase+c];
        return x*convolution[wBase+k];
    }

    private static float ReferenceConv(PeelDecoder model,ReadOnlySpan<long> tokens,int tokenBase,int j)
        =>ReferenceConvValues(model.embedding,model.convolution,tokens,tokenBase,j);

    internal static float ReferenceConvValues(float[] embedding,float[] convolution,ReadOnlySpan<long> tokens,int tokenBase,int j)
    {
        int groupBase=(j/4)*4,wBase=j*4*Context;
        float l0=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,0);
        float l1=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,1);
        float l2=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,2);
        float l3=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,3);
        float l4=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,4);
        float l5=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,5);
        float l6=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,6);
        float l7=0f+ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,7);
        l0+=ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,8);
        l1+=ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,9);
        l2+=ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,10);
        l3+=ReferenceProduct(embedding,convolution,tokens,tokenBase,groupBase,wBase,11);
        l4+=0f;l5+=0f;l6+=0f;l7+=0f;
        float lo=l0+l1;lo+=l2;lo+=l3;
        float hi=l4+l5;hi+=l6;hi+=l7;
        return (lo+hi)+0f;
    }

    internal sealed class Session
    {
        private readonly PeelDecoder model;
        private readonly PeelDecoderMath math;
        private readonly float[] activation = new float[MaxRows * Width];
        private readonly byte[] quantized = new byte[MaxRows * Width];

        internal Session(PeelDecoder model,PeelDecoderMath math=PeelDecoderMath.Portable)
        {
            this.model = model ?? throw new ArgumentNullException(nameof(model));
            if(math!=PeelDecoderMath.Portable&&math!=PeelDecoderMath.OrtCpu1232X64)
                throw new ArgumentOutOfRangeException(nameof(math));
            this.math=math;
        }

        internal void Run(ReadOnlySpan<long> tokens, Span<float> output, int rows, PeelDotProfile profile)
        {
            if (rows < 1 || rows > MaxRows || tokens.Length != rows * Context || output.Length != rows * Width)
                throw new ArgumentException("Invalid decoder shape.");
            if (profile != PeelDotProfile.ExactInt32 && profile != PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));
            for (int i = 0; i < tokens.Length; ++i)
                if (tokens[i] >= Vocabulary)
                    throw new ArgumentOutOfRangeException(nameof(tokens));

            float high = 0f;
            for (int r = 0; r < rows; ++r)
            {
                int tokenBase = r * Context;
                for (int j = 0; j < Width; ++j)
                {
                    int groupBase = (j / 4) * 4, wBase = j * 4 * Context;
                    float sum = 0f;
                    if(math==PeelDecoderMath.OrtCpu1232X64)
                        sum=ReferenceConv(model,tokens,tokenBase,j);
                    else
                    {
                        for (int c = 0; c < 4; ++c)
                        {
                            for (int t = 0; t < Context; ++t)
                            {
                                long token = tokens[tokenBase + t];
                                if (token < 0) continue;
                                float x = model.embedding[(int)token * Width + groupBase + c];
                                float weight = model.convolution[wBase + c * Context + t];
                                sum += x * weight;
                            }
                        }
                    }
                    float h = MathF.Max(sum, 0f);
                    activation[r * Width + j] = h;
                    high = MathF.Max(high, h);
                }
            }
            float scale = high == 0f ? 1f : high / 255f;
            if (!float.IsFinite(scale) || scale <= 0f)
                throw new ArgumentException("Unrepresentable decoder dynamic range.");
            for (int i = 0; i < rows * Width; ++i)
                quantized[i] = (byte)Math.Clamp(MathF.Round(activation[i] / scale, MidpointRounding.ToEven), 0f, 255f);

            bool sat = profile == PeelDotProfile.LegacySaturatingPairs;
            for (int r = 0; r < rows; ++r)
            {
                int qBase = r * Width;
                for (int j = 0; j < Width; ++j)
                {
                    int wBase = j * Width, sum = 0;
                    for (int k = 0; k < Width; k += 2)
                    {
                        int pair = quantized[qBase + k] * model.weights[wBase + k]
                            + quantized[qBase + k + 1] * model.weights[wBase + k + 1];
                        sum += sat ? Math.Clamp(pair, short.MinValue, short.MaxValue) : pair;
                    }
                    output[r * Width + j] = (float)sum * (scale * model.scales[j]) + model.bias[j];
                }
            }
        }
    }
}

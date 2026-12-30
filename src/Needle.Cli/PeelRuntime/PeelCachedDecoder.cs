using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;
using System.Runtime.CompilerServices;

namespace Needle.Experimental.Peel;

internal sealed class PeelCachedDecoder
{
    internal const int Context = 3, Width = 512, Vocabulary = 500, MaxRows = 4;
    private readonly float[] embedding, convolution, scales, bias;
    private readonly sbyte[] weights;

    private PeelCachedDecoder(float[] embedding, float[] convolution, sbyte[] weights, float[] scales, float[] bias)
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


    internal static PeelCachedDecoder LoadPinned(PeelPinnedModelTensors model)
    {
        model.RequireZero("b.weight_Transposed_zero_point", Width);
        var e = model.Require("a.embedding.weight", PeelTensorType.Float, Vocabulary, Width).CopyFloats();
        var c = model.Require("a.conv.weight", PeelTensorType.Float, Width, 4, Context).CopyFloats();
        var w = model.Require("b.weight_Transposed_quantized", PeelTensorType.Int8, Width, Width).CopyTransposedInt8();
        var s = model.Require("b.weight_Transposed_scale", PeelTensorType.Float, Width).CopyFloats();
        var b = model.Require("b.bias", PeelTensorType.Float, Width).CopyFloats();
        return new PeelCachedDecoder(e, c, w, s, b);
    }

    internal static PeelCachedDecoder Load(string directory)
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
        return new PeelCachedDecoder(e, c, w, s, b);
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

    internal sealed class Session
    {
        internal const int MaxCacheRows = 64;
        private readonly PeelCachedDecoder model;
        private readonly PeelDecoderMath math;
        private readonly float[] activation = new float[MaxRows * Width];
        private readonly byte[] quantized = new byte[MaxRows * Width];
        private readonly ActivationEntry[] activationEntries;
        private readonly ProjectionEntry[] projectionEntries;
        private readonly float[] cachedActivation, cachedOutput;
        private readonly byte[] cachedQuantized;
        private long clock;

        private readonly struct HistoryKey
        {
            private readonly long a, b, c;
            private readonly PeelDotProfile profile;
            internal HistoryKey(ReadOnlySpan<long> t, int offset, PeelDotProfile profile)
            { a=t[offset]; b=t[offset+1]; c=t[offset+2]; this.profile=profile; }
            internal bool Matches(in HistoryKey other)
                => a==other.a&&b==other.b&&c==other.c&&profile==other.profile;
        }
        private struct ActivationEntry
        {
            internal HistoryKey Key;
            internal float Maximum;
            internal long Stamp;
        }
        private struct ProjectionEntry
        {
            internal HistoryKey Key;
            internal int ScaleBits, Zero;
            internal long Stamp;
        }

        internal int Capacity => activationEntries.Length;
        internal int CachePayloadBytes => checked(Capacity*(2*Width*sizeof(float)+Width*sizeof(byte)
            +Unsafe.SizeOf<ActivationEntry>()+Unsafe.SizeOf<ProjectionEntry>()));
        internal int ActivationMetadataBytesPerRow=>Unsafe.SizeOf<ActivationEntry>();
        internal int ProjectionMetadataBytesPerRow=>Unsafe.SizeOf<ProjectionEntry>();
        internal long ActivationHits { get; private set; }
        internal long ActivationMisses { get; private set; }
        internal long ActivationEvictions { get; private set; }
        internal long ProjectionHits { get; private set; }
        internal long ProjectionMisses { get; private set; }
        internal long ProjectionEvictions { get; private set; }

        internal Session(PeelCachedDecoder model, int cacheCapacity=0, PeelDecoderMath math=PeelDecoderMath.Portable)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));
            if((uint)cacheCapacity>MaxCacheRows)throw new ArgumentOutOfRangeException(nameof(cacheCapacity));
            if(math!=PeelDecoderMath.Portable&&math!=PeelDecoderMath.OrtCpu1232X64)
                throw new ArgumentOutOfRangeException(nameof(math));
            this.math=math;
            activationEntries=cacheCapacity==0?Array.Empty<ActivationEntry>():new ActivationEntry[cacheCapacity];
            projectionEntries=cacheCapacity==0?Array.Empty<ProjectionEntry>():new ProjectionEntry[cacheCapacity];
            cachedActivation=cacheCapacity==0?Array.Empty<float>():new float[cacheCapacity*Width];
            cachedOutput=cacheCapacity==0?Array.Empty<float>():new float[cacheCapacity*Width];
            cachedQuantized=cacheCapacity==0?Array.Empty<byte>():new byte[cacheCapacity*Width];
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

            if(clock>long.MaxValue-2*MaxRows)
            {
                Array.Clear(activationEntries,0,activationEntries.Length);
                Array.Clear(projectionEntries,0,projectionEntries.Length);
                clock=0;
            }

            float high=0f;
            for(int r=0;r<rows;r++)
            {
                int tokenBase=r*Context, rowBase=r*Width;
                var history=new HistoryKey(tokens,tokenBase,profile);
                int found=FindActivation(in history);
                float rowMaximum=0f;
                if(found>=0)
                {
                    var cached=cachedActivation.AsSpan(found*Width,Width);
                    cached.CopyTo(activation.AsSpan(rowBase,Width));
                    rowMaximum=activationEntries[found].Maximum;
                    activationEntries[found].Stamp=++clock;
                    ActivationHits++;
                }
                else
                {
                    for(int j=0;j<Width;j++)
                    {
                        int groupBase=(j/4)*4,wBase=j*4*Context;
                        float sum=0f;
                        if(math==PeelDecoderMath.OrtCpu1232X64)
                            sum=PeelDecoder.ReferenceConvValues(model.embedding,model.convolution,tokens,tokenBase,j);
                        else
                        {
                            for(int c=0;c<4;c++)
                            {
                                for(int t=0;t<Context;t++)
                                {
                                    long token=tokens[tokenBase+t];
                                    if(token<0)continue;
                                    float x=model.embedding[(int)token*Width+groupBase+c];
                                    float weight=model.convolution[wBase+c*Context+t];
                                    sum+=x*weight;
                                }
                            }
                        }
                        float h=MathF.Max(sum,0f);
                        activation[rowBase+j]=h;
                        rowMaximum=MathF.Max(rowMaximum,h);
                    }
                    ActivationMisses++;
                    if(Capacity>0)
                    {
                        int slot=ActivationVictim();
                        if(activationEntries[slot].Stamp!=0)ActivationEvictions++;
                        activation.AsSpan(rowBase,Width).CopyTo(cachedActivation.AsSpan(slot*Width,Width));
                        activationEntries[slot]=new ActivationEntry{Key=history,Maximum=rowMaximum,Stamp=++clock};
                    }
                }
                high=MathF.Max(high,rowMaximum);
            }

            float scale=high==0f?1f:high/255f;
            if(!float.IsFinite(scale)||scale<=0f)throw new ArgumentException("Unrepresentable decoder dynamic range.");
            int scaleBits=BitConverter.SingleToInt32Bits(scale);
            const int zero=0;
            bool sat=profile==PeelDotProfile.LegacySaturatingPairs;
            for(int r=0;r<rows;r++)
            {
                int qBase=r*Width;
                var history=new HistoryKey(tokens,r*Context,profile);
                int found=FindProjection(in history,scaleBits,zero);
                if(found>=0)
                {
                    cachedQuantized.AsSpan(found*Width,Width).CopyTo(quantized.AsSpan(qBase,Width));
                    cachedOutput.AsSpan(found*Width,Width).CopyTo(output.Slice(qBase,Width));
                    projectionEntries[found].Stamp=++clock;
                    ProjectionHits++;
                    continue;
                }

                ProjectionMisses++;
                for(int i=0;i<Width;i++)
                    quantized[qBase+i]=(byte)Math.Clamp(MathF.Round(activation[qBase+i]/scale,MidpointRounding.ToEven),0f,255f);
                for(int j=0;j<Width;j++)
                {
                    int wBase=j*Width,sum=0;
                    for(int k=0;k<Width;k+=2)
                    {
                        int pair=quantized[qBase+k]*model.weights[wBase+k]
                            +quantized[qBase+k+1]*model.weights[wBase+k+1];
                        sum+=sat?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
                    }
                    output[qBase+j]=(float)sum*(scale*model.scales[j])+model.bias[j];
                }

                if(Capacity>0)
                {
                    int slot=ProjectionVictim();
                    if(projectionEntries[slot].Stamp!=0)ProjectionEvictions++;
                    quantized.AsSpan(qBase,Width).CopyTo(cachedQuantized.AsSpan(slot*Width,Width));
                    output.Slice(qBase,Width).CopyTo(cachedOutput.AsSpan(slot*Width,Width));
                    projectionEntries[slot]=new ProjectionEntry{Key=history,ScaleBits=scaleBits,Zero=zero,Stamp=++clock};
                }
            }
        }

        private int FindActivation(in HistoryKey key)
        {
            for(int i=0;i<activationEntries.Length;i++)
                if(activationEntries[i].Stamp!=0&&activationEntries[i].Key.Matches(in key))return i;
            return -1;
        }

        private int FindProjection(in HistoryKey key,int scaleBits,int zero)
        {
            for(int i=0;i<projectionEntries.Length;i++)
                if(projectionEntries[i].Stamp!=0&&projectionEntries[i].Key.Matches(in key)
                    &&projectionEntries[i].ScaleBits==scaleBits&&projectionEntries[i].Zero==zero)return i;
            return -1;
        }

        private int ActivationVictim()
        {
            int victim=0;
            for(int i=0;i<activationEntries.Length;i++)
            {
                if(activationEntries[i].Stamp==0)return i;
                if(activationEntries[i].Stamp<activationEntries[victim].Stamp)victim=i;
            }
            return victim;
        }

        private int ProjectionVictim()
        {
            int victim=0;
            for(int i=0;i<projectionEntries.Length;i++)
            {
                if(projectionEntries[i].Stamp==0)return i;
                if(projectionEntries[i].Stamp<projectionEntries[victim].Stamp)victim=i;
            }
            return victim;
        }
    }
}

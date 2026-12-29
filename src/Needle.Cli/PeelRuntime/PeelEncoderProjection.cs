using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelProjectionMath { Portable, OrtCpu1232X64 }

internal sealed class PeelEncoderProjection
{
    internal const int Channels=128,Freq=19,Width=Channels*Freq,Hidden=192;
    internal const int MinRows=1,MaxRows=1496;
    internal const int TensorBytes=Width*Hidden+Hidden*3*sizeof(float);
    internal const int WeightSumBytes=Hidden*sizeof(int);
    private const float NormGain=0.42858564853668213f;
    private readonly sbyte[] weights;
    private readonly float[] scales,bias,normBias;
    private readonly int[] weightSum;

    private PeelEncoderProjection(sbyte[] weights,float[] scales,float[] bias,float[] normBias)
    {
        this.weights=weights;this.scales=scales;this.bias=bias;this.normBias=normBias;
        weightSum=new int[Hidden];
        for(int j=0;j<Hidden;++j)
        {
            if(scales[j]<=0f)throw new InvalidDataException("Invalid projection scale.");
            int sum=0;
            for(int k=0;k<Width;++k)
            {
                int w=weights[j*Width+k];
                if(w==-128)throw new InvalidDataException("Unexpected int8 weight.");
                sum+=w;
            }
            weightSum[j]=sum;
        }
    }

    internal static PeelEncoderProjection LoadPinned(PeelPinnedModelTensors table)
    {
        var zero = PeelInitialTensorData.Require(table,"onnx::MatMul_9544_zero_point",PeelTensorType.Int8,
            "5d89f056865052bcb89c910d2d62872e029fb273c3db03f8968a52a41593c1b5",Hidden);
        foreach(byte value in zero.Bytes)
            if(value != 0)throw new InvalidDataException("Unexpected projection zero point.");
        var raw = PeelInitialTensorData.Require(table,"onnx::MatMul_9544_quantized",PeelTensorType.Int8,
            "af92822f9612cabe293ab95df28aa74d79326aa9d7fa2362de37261d9080445c",Width,Hidden);
        var w = raw.CopyTransposedInt8();
        PeelInitialTensorData.VerifyDigest(MemoryMarshal.AsBytes(w.AsSpan()),
            "f544318ada38cc349d9ce32c80549dbd609f0cb69f9907acd74af184a0557a3f","transposed projection");
        return new PeelEncoderProjection(w,
            PeelInitialTensorData.Floats(table,"onnx::MatMul_9544_scale","b345c9f6df7cd3852172216cf97e5139981dbb51d56fe87cd8ac22d9b813c56d",Hidden),
            PeelInitialTensorData.Floats(table,"a.out.bias","939e03b9bebd61f6dc321e71fa3d2c60bd01d643498ee436dba4ef98019bac1c",Hidden),
            PeelInitialTensorData.Floats(table,"a.out_norm.bias","71c4733d82648ee04df0e8a1c5a62fd67af184df6251e5c9b0e640e3547deb45",Hidden));
    }

    internal static PeelEncoderProjection Load(string directory)
    {
        byte[] raw=Read(directory,"projection-w.i8",Width*Hidden,
            "f544318ada38cc349d9ce32c80549dbd609f0cb69f9907acd74af184a0557a3f");
        var w=new sbyte[raw.Length];Buffer.BlockCopy(raw,0,w,0,raw.Length);
        return new PeelEncoderProjection(w,
            ReadFloats(directory,"projection-scales.f32",Hidden,"b345c9f6df7cd3852172216cf97e5139981dbb51d56fe87cd8ac22d9b813c56d"),
            ReadFloats(directory,"projection-bias.f32",Hidden,"939e03b9bebd61f6dc321e71fa3d2c60bd01d643498ee436dba4ef98019bac1c"),
            ReadFloats(directory,"projection-norm-bias.f32",Hidden,"71c4733d82648ee04df0e8a1c5a62fd67af184df6251e5c9b0e640e3547deb45"));
    }

    private static byte[] Read(string directory,string file,int count,string sha)
    {
        byte[] data=File.ReadAllBytes(Path.Combine(directory,file));
        if(data.Length!=count||!Convert.ToHexString(SHA256.HashData(data)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned projection tensor identity: "+file);
        return data;
    }
    private static float[] ReadFloats(string directory,string file,int count,string sha)
    {
        byte[] data=Read(directory,file,count*sizeof(float),sha);
        var result=new float[count];
        for(int i=0;i<count;++i)
        {
            result[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i*4,4)));
            if(!float.IsFinite(result[i]))throw new InvalidDataException("Nonfinite projection tensor.");
        }
        return result;
    }

    private static void CheckRows(int rows)
    {
        if(rows<MinRows||rows>MaxRows)throw new ArgumentOutOfRangeException(nameof(rows));
    }

    internal sealed class Diagnostics
    {
        internal readonly int Rows;
        internal readonly float[] Flat,Raw,Biased,Centered,Squared,Mean,Inverse,Factor,Normalized;
        internal readonly byte[] Quantized;

        internal Diagnostics(int rows)
        {
            CheckRows(rows);Rows=rows;
            Flat=new float[rows*Width];Quantized=new byte[rows*Width];
            int n=rows*Hidden;
            Raw=new float[n];Biased=new float[n];Centered=new float[n];Squared=new float[n];Normalized=new float[n];
            Mean=new float[rows];Inverse=new float[rows];Factor=new float[rows];
        }
        internal bool Aliases(ReadOnlySpan<float> x) =>
            x.Overlaps(Flat)||x.Overlaps(Raw)||x.Overlaps(Biased)||x.Overlaps(Centered)||
            x.Overlaps(Squared)||x.Overlaps(Mean)||x.Overlaps(Inverse)||x.Overlaps(Factor)||
            x.Overlaps(Normalized)||MemoryMarshal.AsBytes(x).Overlaps(Quantized);
    }

    internal sealed class Session
    {
        internal const int ScratchPayloadBytes=Width+Hidden*sizeof(float);
        private readonly PeelEncoderProjection model;
        private readonly byte[] q=new byte[Width];
        private readonly float[] values=new float[Hidden];
        private readonly bool reference;

        internal Session(PeelEncoderProjection model,PeelProjectionMath math=PeelProjectionMath.Portable)
        {
            if(math!=PeelProjectionMath.Portable&&math!=PeelProjectionMath.OrtCpu1232X64)
                throw new ArgumentOutOfRangeException(nameof(math));
            this.model=model??throw new ArgumentNullException(nameof(model));
            reference=math==PeelProjectionMath.OrtCpu1232X64;
        }

        internal (float Scale,int ZeroPoint) Run(ReadOnlySpan<float> x,Span<float> output,int rows,PeelDotProfile profile)
        {
            var p=Validate(x,output,rows,profile);
            RunCore(x,output,rows,profile,p.Scale,p.ZeroPoint,null);
            return p;
        }

        internal (float Scale,int ZeroPoint) RunDiagnostic(ReadOnlySpan<float> x,Span<float> output,int rows,PeelDotProfile profile,Diagnostics diagnostic)
        {
            var p=Validate(x,output,rows,profile);
            if(diagnostic==null||diagnostic.Rows!=rows||diagnostic.Aliases(x)||diagnostic.Aliases(output))
                throw new ArgumentException("Invalid or aliased projection diagnostics.",nameof(diagnostic));
            RunCore(x,output,rows,profile,p.Scale,p.ZeroPoint,diagnostic);
            return p;
        }

        private static (float Scale,int ZeroPoint) Validate(ReadOnlySpan<float> x,Span<float> output,int rows,PeelDotProfile profile)
        {
            CheckRows(rows);
            if(x.Length!=rows*Width||output.Length!=rows*Hidden||x.Overlaps(output))
                throw new ArgumentException("Invalid projection shape or aliased destination.");
            if(profile!=PeelDotProfile.ExactInt32&&profile!=PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));

            float low=0f,high=0f;
            foreach(float value in x)
            {
                if(!float.IsFinite(value)||value < -32768f||value > 32768f)
                    throw new ArgumentException("Projection input must be finite and bounded.",nameof(x));
                low=MathF.Min(low,value);
                high=MathF.Max(high,value);
            }
            float scale=low==high?1f:(high-low)/255f;
            if(!float.IsFinite(scale)||scale<=0f)
                throw new ArgumentException("Unrepresentable projection dynamic range.");
            int zero=(int)Math.Clamp(MathF.Round(-low/scale,MidpointRounding.ToEven),0f,255f);
            return(scale,zero);
        }

        private void RunCore(ReadOnlySpan<float> x,Span<float> output,int rows,PeelDotProfile profile,float scale,int zero,Diagnostics? d)
        {
            int plane=rows*Freq;
            bool saturating=profile==PeelDotProfile.LegacySaturatingPairs;
            for(int r=0;r<rows;++r)
            {
                for(int c=0;c<Channels;++c)
                {
                    int xb=c*plane+r*Freq,qb=c*Freq;
                    for(int f=0;f<Freq;++f)
                    {
                        float value=x[xb+f];
                        byte u=(byte)Math.Clamp(MathF.Round(value/scale,MidpointRounding.ToEven)+zero,0f,255f);
                        q[qb+f]=u;
                        if(d!=null)
                        {
                            int at=r*Width+qb+f;
                            d.Flat[at]=value;d.Quantized[at]=u;
                        }
                    }
                }

                float squares=0f;
                for(int j=0;j<Hidden;++j)
                {
                    int wb=j*Width,sum=0;
                    for(int k=0;k<Width;k+=2)
                    {
                        int pair=q[k]*model.weights[wb+k]+q[k+1]*model.weights[wb+k+1];
                        sum+=saturating?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
                    }
                    sum-=zero*model.weightSum[j];
                    float raw=(float)sum*(scale*model.scales[j]);
                    float v=raw+model.bias[j];
                    values[j]=v;
                    if(!reference||d!=null)
                    {
                        float centered=v-model.normBias[j];
                        float sq=centered*centered;
                        if(!reference)squares+=sq;
                        if(d!=null)
                        {
                            int at=r*Hidden+j;
                            d.Raw[at]=raw;d.Biased[at]=v;d.Centered[at]=centered;d.Squared[at]=sq;
                        }
                    }
                }

                float mean=reference?Needle.Peel.Native.PeelBiasNorm.ReferenceMean(values,model.normBias):squares/Hidden;
                if(!float.IsFinite(mean)||mean<=0f)
                    throw new ArithmeticException("Degenerate projection normalization.");
                float inverse=MathF.Pow(mean,-0.5f);
                float gain=inverse*NormGain;
                if(!float.IsFinite(gain))
                    throw new ArithmeticException("Nonfinite projection normalization.");
                if(d!=null)
                {
                    d.Mean[r]=mean;d.Inverse[r]=inverse;d.Factor[r]=gain;
                }
                for(int j=0;j<Hidden;++j)
                {
                    float normalized=values[j]*gain;
                    int at=r*Hidden+j;
                    output[at]=normalized;
                    if(d!=null)d.Normalized[at]=normalized;
                }
            }
        }
    }
}

using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelFfMath { Portable, OrtCpu1232X64 }

internal sealed partial class PeelFeedForward
{
    internal const int MinRows=1,MaxRows=1496;
    internal readonly int Width,Hidden;
    internal int TensorBytes=>2*Width*Hidden+2*(Width+Hidden)*sizeof(float);
    internal int SumBytes=>(Width+Hidden)*sizeof(int);
    private readonly sbyte[] w1,w2;
    private readonly float[] sc1,sc2,b1,b2;
    private readonly int[] sum1,sum2;

    private PeelFeedForward(int width,int hidden,sbyte[] w1,float[] sc1,float[] b1,sbyte[] w2,float[] sc2,float[] b2)
    {
        if(width<=0||hidden<=0||(width&1)!=0||(hidden&1)!=0||width>512||hidden>1920)
            throw new ArgumentException("Unsupported FF shape.");
        Width=width;Hidden=hidden;
        if(w1.Length!=width*hidden||w2.Length!=hidden*width||sc1.Length!=hidden||b1.Length!=hidden||
            sc2.Length!=width||b2.Length!=width)
            throw new InvalidDataException("Wrong FF tensor shape.");
        this.w1=w1;this.w2=w2;this.sc1=sc1;this.sc2=sc2;this.b1=b1;this.b2=b2;
        sum1=WeightSums(w1,width,hidden,sc1,b1);
        sum2=WeightSums(w2,hidden,width,sc2,b2);
    }

    private static int[] WeightSums(sbyte[] weights,int input,int output,float[] scales,float[] bias)
    {
        var sums=new int[output];
        for(int j=0;j<output;++j)
        {
            if(!float.IsFinite(scales[j])||scales[j]<=0f||!float.IsFinite(bias[j]))
                throw new InvalidDataException("Invalid FF scale or bias.");
            int sum=0;
            for(int i=0;i<input;++i)
            {
                int w=weights[j*input+i];
                if(w==-128)throw new InvalidDataException("Unexpected FF int8 weight.");
                sum+=w;
            }
            sums[j]=sum;
        }
        return sums;
    }

    internal static PeelFeedForward LoadFirst(string directory)
    {
        const int D=192,H=384;
        return new PeelFeedForward(D,H,
            ReadWeights(directory,"ffn-w1.i8",D*H,"20cd83720c9bfacd0fc56f7d1a9068bed5d1a0dc520c158578f543f41cb8b2c7"),
            ReadFloats(directory,"ffn-s1.f32",H,"776f034e8aae4a9165a60ff4a09f26b47c300f5dfaab5a21b5a2325014e071f5"),
            ReadFloats(directory,"ffn-b1.f32",H,"482297a5ce5fef222850685fe45c4551c7522433d8bd500bde489c7d510312ef"),
            ReadWeights(directory,"ffn-w2.i8",H*D,"767a56dcd643df35c93e0a10849a163a138339ba18c3eb2a647f781aab8a5517"),
            ReadFloats(directory,"ffn-s2.f32",D,"67d89fb41bbfde2bccbd2668f8c872d5d61b330ac580ea5667dd810135da1dbe"),
            ReadFloats(directory,"ffn-b2.f32",D,"9b6bdb35e9875727a869c2301fa3df2c61d358483e2a7e0dcc17fa31c19b09f0"));
    }

    private static byte[] Read(string directory,string file,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,file));
        if(raw.Length!=count||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned FF tensor identity: "+file);
        return raw;
    }
    private static sbyte[] ReadWeights(string directory,string file,int count,string sha)
    {
        byte[] raw=Read(directory,file,count,sha);
        var result=new sbyte[count];Buffer.BlockCopy(raw,0,result,0,count);return result;
    }
    private static float[] ReadFloats(string directory,string file,int count,string sha)
    {
        byte[] raw=Read(directory,file,count*sizeof(float),sha);
        var result=new float[count];
        for(int i=0;i<count;++i)
            result[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return result;
    }

    internal int WorkspaceElements(int rows)
    {
        CheckRows(rows);return rows*Hidden;
    }
    private static void CheckRows(int rows)
    {
        if(rows<MinRows||rows>MaxRows)throw new ArgumentOutOfRangeException(nameof(rows));
    }

    internal sealed class Diagnostics
    {
        internal readonly int Rows,Width,Hidden;
        internal readonly byte[] Q1,Q2;
        internal readonly float[] Raw1,Biased1,Shifted,Safe,Activated,Raw2,Biased2;
        internal Diagnostics(PeelFeedForward model,int rows)
        {
            CheckRows(rows);Rows=rows;Width=model.Width;Hidden=model.Hidden;
            int i=rows*Width,h=rows*Hidden;
            Q1=new byte[i];Q2=new byte[h];Raw1=new float[h];Biased1=new float[h];
            Shifted=new float[h];Safe=new float[h];Activated=new float[h];
            Raw2=new float[i];Biased2=new float[i];
        }
        internal bool Aliases(ReadOnlySpan<float> x)=>
            x.Overlaps(Raw1)||x.Overlaps(Biased1)||x.Overlaps(Shifted)||x.Overlaps(Safe)||
            x.Overlaps(Activated)||x.Overlaps(Raw2)||x.Overlaps(Biased2)||
            MemoryMarshal.AsBytes(x).Overlaps(Q1)||MemoryMarshal.AsBytes(x).Overlaps(Q2);
    }

    private static float Activate(float value,out float shifted,out float safe,PeelFfMath math)
    {
        shifted=value-4f;
        float logged=math==PeelFfMath.OrtCpu1232X64?
            PeelMlasReferenceConv.Log(PeelMlasReferenceConv.Exp(shifted)+1f):
            MathF.Log(MathF.Exp(shifted)+1f);
        safe=float.IsPositiveInfinity(logged)?shifted:logged;
        return (safe-value*0.08f)-0.035f;
    }
    private static (float Scale,int Zero) Parameters(float low,float high)
    {
        float scale=low==high?1f:(high-low)/255f;
        if(!float.IsFinite(scale)||scale<=0f)throw new ArgumentException("Unrepresentable FF dynamic range.");
        int z=(int)Math.Clamp(MathF.Round(-low/scale,MidpointRounding.ToEven),0f,255f);
        return(scale,z);
    }
    private static byte Quantize(float value,float scale,int z)=>
        (byte)Math.Clamp(MathF.Round(value/scale,MidpointRounding.ToEven)+z,0f,255f);

    private static float Project(byte[] q,sbyte[] w,int width,int output,int weightSum,float weightScale,float inputScale,int z,bool sat)
    {
        int wb=output*width,sum=0;
        for(int k=0;k<width;k+=2)
        {
            int pair=q[k]*w[wb+k]+q[k+1]*w[wb+k+1];
            sum+=sat?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
        }
        sum-=z*weightSum;
        return (float)sum*(inputScale*weightScale);
    }

    internal sealed class Session
    {
        private readonly PeelFeedForward model;
        private readonly PeelFfMath math;
        private readonly byte[] q1,q2;
        internal int ScratchPayloadBytes=>q1.Length+q2.Length;
        internal Session(PeelFeedForward model,PeelFfMath math=PeelFfMath.Portable)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));
            if(math!=PeelFfMath.Portable&&math!=PeelFfMath.OrtCpu1232X64)throw new ArgumentOutOfRangeException(nameof(math));this.math=math;
            q1=new byte[model.Width];q2=new byte[model.Hidden];
        }

        internal (float Scale1,int Zero1,float Scale2,int Zero2) Run(
            ReadOnlySpan<float> x,Span<float> y,int rows,PeelDotProfile profile,
            Span<float> cachedHidden=default,Diagnostics? diagnostic=null)
        {
            CheckRows(rows);
            int D=model.Width,H=model.Hidden;
            if(x.Length!=rows*D||y.Length!=x.Length||x.Overlaps(y))
                throw new ArgumentException("Invalid FF matrix shape or aliased input/output.");
            if(profile!=PeelDotProfile.ExactInt32&&profile!=PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));
            if(!cachedHidden.IsEmpty&&(cachedHidden.Length!=rows*H||x.Overlaps(cachedHidden)||y.Overlaps(cachedHidden)))
                throw new ArgumentException("Invalid or aliased FF cache.",nameof(cachedHidden));
            if(diagnostic!=null&&(diagnostic.Rows!=rows||diagnostic.Width!=D||diagnostic.Hidden!=H||
                diagnostic.Aliases(x)||diagnostic.Aliases(y)||diagnostic.Aliases(cachedHidden)))
                throw new ArgumentException("Invalid or aliased FF diagnostic.",nameof(diagnostic));

            float lo1=0f,hi1=0f;
            foreach(float v in x)
            {
                if(!float.IsFinite(v)||v < -32768f||v > 32768f)
                    throw new ArgumentException("FF features must be finite and bounded.",nameof(x));
                lo1=MathF.Min(lo1,v);hi1=MathF.Max(hi1,v);
            }
            var p1=Parameters(lo1,hi1);
            bool sat=profile==PeelDotProfile.LegacySaturatingPairs;

            float lo2=0f,hi2=0f;
            for(int r=0;r<rows;++r)
            {
                Pack1(x,r*D,p1.Scale,p1.Zero);
                if(diagnostic!=null)q1.AsSpan().CopyTo(diagnostic.Q1.AsSpan(r*D,D));
                for(int j=0;j<H;++j)
                {
                    float raw=Project(q1,model.w1,D,j,model.sum1[j],model.sc1[j],p1.Scale,p1.Zero,sat);
                    float v=raw+model.b1[j];
                    float a=Activate(v,out float shifted,out float safe,math);
                    if(!float.IsFinite(a))throw new ArithmeticException("Nonfinite FF activation.");
                    lo2=MathF.Min(lo2,a);hi2=MathF.Max(hi2,a);
                    int at=r*H+j;
                    if(!cachedHidden.IsEmpty)cachedHidden[at]=a;
                    if(diagnostic!=null)
                    {
                        diagnostic.Raw1[at]=raw;diagnostic.Biased1[at]=v;
                        diagnostic.Shifted[at]=shifted;diagnostic.Safe[at]=safe;diagnostic.Activated[at]=a;
                    }
                }
            }
            var p2=Parameters(lo2,hi2);

            for(int r=0;r<rows;++r)
            {
                if(cachedHidden.IsEmpty)Pack1(x,r*D,p1.Scale,p1.Zero);
                for(int j=0;j<H;++j)
                {
                    float a;
                    if(!cachedHidden.IsEmpty)a=cachedHidden[r*H+j];
                    else
                    {
                        float raw=Project(q1,model.w1,D,j,model.sum1[j],model.sc1[j],p1.Scale,p1.Zero,sat);
                        a=Activate(raw+model.b1[j],out _,out _,math);
                    }
                    q2[j]=Quantize(a,p2.Scale,p2.Zero);
                }
                if(diagnostic!=null)q2.AsSpan().CopyTo(diagnostic.Q2.AsSpan(r*H,H));
                for(int j=0;j<D;++j)
                {
                    float raw=Project(q2,model.w2,H,j,model.sum2[j],model.sc2[j],p2.Scale,p2.Zero,sat);
                    float v=raw+model.b2[j];
                    int at=r*D+j;
                    y[at]=x[at]+v;
                    if(diagnostic!=null){diagnostic.Raw2[at]=raw;diagnostic.Biased2[at]=v;}
                }
            }
            return(p1.Scale,p1.Zero,p2.Scale,p2.Zero);
        }

        private void Pack1(ReadOnlySpan<float> x,int offset,float scale,int zero)
        {
            for(int i=0;i<model.Width;++i)q1[i]=Quantize(x[offset+i],scale,zero);
        }
    }
}

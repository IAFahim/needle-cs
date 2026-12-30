using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelNonlinearAttention
{
    internal const int C=192,V=144,Packed=432,Heads=4;
    internal readonly int Width,ValueWidth,PackedWidth;
    internal int HeadCount=>Width==512?8:Heads;
    internal readonly record struct Quantization(float Scale,int Zero);
    private readonly sbyte[] iw,ow;
    private readonly float[] isc,ib,osc,ob;
    private readonly int[] isum,osum;
    internal int TensorPayload=>iw.Length+ow.Length+(isc.Length+ib.Length+osc.Length+ob.Length)*4;
    internal int SumPayload=>(isum.Length+osum.Length)*4;
    private PeelNonlinearAttention(int width,sbyte[] iw,float[] isc,float[] ib,sbyte[] ow,float[] osc,float[] ob)
    {
        if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));
        Width=width;ValueWidth=3*width/4;PackedWidth=3*ValueWidth;
        this.iw=iw;this.isc=isc;this.ib=ib;this.ow=ow;this.osc=osc;this.ob=ob;
        isum=Sums(iw,isc,ib,Width,PackedWidth);osum=Sums(ow,osc,ob,ValueWidth,Width);
    }
    internal static PeelNonlinearAttention Load(string dir)=>LoadLayer(dir,0);
    internal static PeelNonlinearAttention LoadLayer(string dir,int layer)
    {
        (int width,string[] ids)=layer switch {
            0=>(192,new[]{NonlinearDigest.IW,NonlinearDigest.IS,NonlinearDigest.IB,NonlinearDigest.OW,NonlinearDigest.OS,NonlinearDigest.OB}),
            1=>(192,BlockAttentionDigest.nonlin1),
            2=>(256,Stage1AttentionDigest.Nonlin),
            3=>(256,Stage1Layer1AttentionDigest.Nonlin),
            4=>(384,Stage2AttentionDigest.Nonlin),
            5=>(384,Stage2Layer1AttentionDigest.Nonlin),
            6=>(384,Stage2Layer2AttentionDigest.Nonlin),
            7=>(512,Stage3AttentionDigest.Nonlin),
            8=>(512,Stage3Layer1AttentionDigest.Nonlin),
            9=>(512,Stage3Layer2AttentionDigest.Nonlin),
            10=>(512,Stage3Layer3AttentionDigest.Nonlin),
            11=>(384,Stage4Layer0AttentionDigest.Nonlin),
            12=>(384,Stage4Layer1AttentionDigest.Nonlin),
            13=>(384,Stage4Layer2AttentionDigest.Nonlin),
            14=>(256,Stage5Layer0AttentionDigest.Nonlin),
            15=>(256,Stage5Layer1AttentionDigest.Nonlin),
            _=>throw new ArgumentOutOfRangeException(nameof(layer))};
        int v=3*width/4,packed=3*v;
        return new(width,ReadW(dir,"in.i8",width*packed,ids[0]),ReadF(dir,"in.scale.f32",packed,ids[1]),ReadF(dir,"in.bias.f32",packed,ids[2]),
            ReadW(dir,"out.i8",v*width,ids[3]),ReadF(dir,"out.scale.f32",width,ids[4]),ReadF(dir,"out.bias.f32",width,ids[5]));
    }
    private static byte[] Read(string dir,string f,int count,string sha)
    {
        byte[] b=File.ReadAllBytes(Path.Combine(dir,f));
        if(b.Length!=count||!Convert.ToHexString(SHA256.HashData(b)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Pinned nonlin attention tensor identity.");
        return b;
    }
    private static sbyte[] ReadW(string dir,string f,int n,string sha)
    {byte[] raw=Read(dir,f,n,sha);var w=new sbyte[n];Buffer.BlockCopy(raw,0,w,0,n);return w;}
    private static float[] ReadF(string dir,string f,int n,string sha)
    {
        byte[] raw=Read(dir,f,n*4,sha);var a=new float[n];
        for(int i=0;i<n;i++)a[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return a;
    }
    private static int[] Sums(sbyte[] w,float[] s,float[] b,int n,int m)
    {
        if(w.Length!=n*m||s.Length!=m||b.Length!=m||(n&1)!=0)throw new InvalidDataException("Invalid nonlinear affine shape.");
        int[] sum=new int[m];
        for(int j=0;j<m;j++)
        {
            if(!float.IsFinite(s[j])||s[j]<=0||!float.IsFinite(b[j]))throw new InvalidDataException("Invalid affine scale or bias.");
            int v=0;for(int k=0;k<n;k++){int a=w[j*n+k];if(a==-128)throw new InvalidDataException("Invalid int8 affine.");v+=a;}sum[j]=v;
        }
        return sum;
    }
    private static void Profile(PeelAttentionDotProfile p)
    {if(p!=PeelAttentionDotProfile.LegacySaturatingPairs&&p!=PeelAttentionDotProfile.ExactInt32)throw new ArgumentOutOfRangeException(nameof(p));}
    private static Quantization Measure(ReadOnlySpan<float> x)
    {
        float lo=0,hi=0;
        foreach(float v in x)
        {
            if(!float.IsFinite(v)||v< -32768f||v>32768f)throw new ArgumentException("Invalid affine dynamic range.");
            lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);
        }
        float s=lo==hi?1f:(hi-lo)/255f;
        if(!float.IsFinite(s)||s<=0f)throw new ArgumentException("Invalid affine scale.");
        return new(s,(int)Math.Clamp(MathF.Round(-lo/s,MidpointRounding.ToEven),0f,255f));
    }
    private static void Quantize(ReadOnlySpan<float>x,Span<byte> q,Quantization a)
    {for(int k=0;k<x.Length;k++)q[k]=(byte)Math.Clamp(MathF.Round(x[k]/a.Scale,MidpointRounding.ToEven)+a.Zero,0f,255f);}
    private static float Raw(ReadOnlySpan<byte> q,sbyte[] w,float[] s,int[] sum,int j,Quantization p,bool legacy)
    {
        int n=q.Length,b=j*n,total=0;
        for(int k=0;k<n;k+=2)
        {
            int pair=q[k]*w[b+k]+q[k+1]*w[b+k+1];
            total+=legacy?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
        }
        total-=p.Zero*sum[j];
        return (float)total*(p.Scale*s[j]);
    }
    private static float ReferenceTanh(float value)
    {
        float x=Math.Clamp(value,-9f,9f),z=x*x;
        float p=MathF.FusedMultiplyAdd(z,-2.76076847742355e-16f,2.00018790482477e-13f);
        p=MathF.FusedMultiplyAdd(p,z,-8.60467152213735e-11f);
        p=MathF.FusedMultiplyAdd(p,z,5.12229709037114e-08f);
        p=MathF.FusedMultiplyAdd(p,z,1.48572235717979e-05f);
        p=MathF.FusedMultiplyAdd(p,z,6.37261928875436e-04f);
        p=MathF.FusedMultiplyAdd(p,z,4.89352455891786e-03f);
        float q=MathF.FusedMultiplyAdd(z,1.19825839466702e-06f,1.18534705686654e-04f);
        q=MathF.FusedMultiplyAdd(q,z,2.26843463243900e-03f);
        q=MathF.FusedMultiplyAdd(q,z,4.89352518554385e-03f);
        return (p*x)/q;
    }
    internal sealed class Diagnostics
    {
        internal readonly int Rows,Width;
        internal readonly byte[] Q1,Q2;
        internal readonly float[] InRaw,InBias,Tanh,Value,Gated,PostGate,Mix,Post,OutRaw,OutBias;
        internal Diagnostics(int rows,int width=C)
        {
            if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));
            Rows=rows;Width=width;int v=3*width/4,packed=3*v;Q1=new byte[rows*width];Q2=new byte[rows*v];
            InRaw=new float[rows*packed];InBias=new float[rows*packed];
            Tanh=new float[rows*v];Value=new float[rows*v];Gated=new float[rows*v];PostGate=new float[rows*v];Mix=new float[rows*v];Post=new float[rows*v];
            OutRaw=new float[rows*width];OutBias=new float[rows*width];
        }
        internal bool Aliases(ReadOnlySpan<float>x)=>x.Overlaps(InRaw)||x.Overlaps(InBias)||x.Overlaps(Tanh)||x.Overlaps(Value)||
            x.Overlaps(Gated)||x.Overlaps(PostGate)||x.Overlaps(Mix)||x.Overlaps(Post)||x.Overlaps(OutRaw)||x.Overlaps(OutBias)||
            MemoryMarshal.AsBytes(x).Overlaps(Q1)||MemoryMarshal.AsBytes(x).Overlaps(Q2);
    }
    private static int Rows(int time,int batch)
    {
        if(time<1||time>3000||batch<1)throw new ArgumentOutOfRangeException(nameof(time));
        return checked(time*batch);
    }
    internal static int Workspace(int time,int batch,int width=C)
    {
        if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));
        return checked(Rows(time,batch)*(3*width/4)*2);
    }

    internal Quantization Prepare(ReadOnlySpan<float>x,int rows,Span<float> gated,Span<float> postgate,
        PeelAttentionDotProfile profile,Diagnostics? d=null)
    {
        Profile(profile);
        if(rows<1||x.Length!=checked(rows*Width)||gated.Length!=checked(rows*ValueWidth)||postgate.Length!=gated.Length||
            x.Overlaps(gated)||x.Overlaps(postgate)||gated.Overlaps(postgate)||
            (d!=null&&(d.Rows!=rows||d.Width!=Width||d.Aliases(x)||d.Aliases(gated)||d.Aliases(postgate))))
            throw new ArgumentException("Nonlin input/output shape or alias.");
        var a=Measure(x);bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;
        Span<byte> q=stackalloc byte[Width];
        for(int r=0;r<rows;r++)
        {
            Quantize(x.Slice(r*Width,Width),q,a);
            if(d!=null)q.CopyTo(d.Q1.AsSpan(r*Width,Width));
            for(int j=0;j<ValueWidth;j++)
            {
                int j1=j+ValueWidth,j2=j+2*ValueWidth,at=r*ValueWidth+j;
                float r0=Raw(q,iw,isc,isum,j,a,legacy),r1=Raw(q,iw,isc,isum,j1,a,legacy),r2=Raw(q,iw,isc,isum,j2,a,legacy);
                float u=r0+ib[j],v=r1+ib[j1],p=r2+ib[j2];
                float th=legacy?ReferenceTanh(u):MathF.Tanh(u);
                float g=th*v;gated[at]=g;postgate[at]=p;
                if(d!=null)
                {
                    int src=r*PackedWidth+j;d.InRaw[src]=r0;d.InRaw[src+ValueWidth]=r1;d.InRaw[src+2*ValueWidth]=r2;
                    d.InBias[src]=u;d.InBias[src+ValueWidth]=v;d.InBias[src+2*ValueWidth]=p;
                    d.Tanh[at]=th;d.Value[at]=v;d.Gated[at]=g;d.PostGate[at]=p;
                }
            }
        }
        return a;
    }
    private static void CheckProb(ReadOnlySpan<float> p,int time,int batch,int heads)
    {
        if(p.Length!=checked(checked(checked(heads*batch)*time)*time))throw new ArgumentException("Original shared probability shape.");
        foreach(float v in p)if(!float.IsFinite(v)||v<0f||v>1f)throw new ArgumentException("Invalid attention probability.");
    }
    internal static void Mix(ReadOnlySpan<float> gated,ReadOnlySpan<float> postgate,ReadOnlySpan<float> prob,
        int time,int batch,Span<float> post,Span<float> mixed=default,int valueWidth=V)
    {
        if(valueWidth!=144&&valueWidth!=192&&valueWidth!=288&&valueWidth!=384)throw new ArgumentOutOfRangeException(nameof(valueWidth));
        int V=valueWidth;
        int rows=Rows(time,batch),n=checked(rows*V);CheckProb(prob,time,batch,valueWidth==384?8:Heads);
        if(gated.Length!=n||postgate.Length!=n||post.Length!=n||(!mixed.IsEmpty&&mixed.Length!=n)||
           gated.Overlaps(post)||prob.Overlaps(post)||
           (postgate.Overlaps(post,out int off)&&off!=0)||gated.Overlaps(mixed)||postgate.Overlaps(mixed)||
           prob.Overlaps(mixed)||post.Overlaps(mixed))throw new ArgumentException("Nonlin mix shape or alias.");
        for(int q=0;q<time;q++)for(int b=0;b<batch;b++)
        {
            int po=(b*time+q)*time;
            int at=(q*batch+b)*V;
            for(int j=0;j<V;j++)
            {
                float s=0f;
                for(int k=0;k<time;k++)s+=prob[po+k]*gated[(k*batch+b)*V+j];
                if(!mixed.IsEmpty)mixed[at+j]=s;
                post[at+j]=s*postgate[at+j];
            }
        }
    }
    internal Quantization Output(ReadOnlySpan<float> residual,ReadOnlySpan<float> post,int rows,Span<float> y,
        PeelAttentionDotProfile profile,Span<byte> qDebug=default,Span<float> raw=default,Span<float> biased=default)
    {
        Profile(profile);
        if(rows<1||residual.Length!=checked(rows*Width)||y.Length!=residual.Length||post.Length!=checked(rows*ValueWidth)||
            (!qDebug.IsEmpty&&qDebug.Length!=post.Length)||(!raw.IsEmpty&&raw.Length!=y.Length)||(!biased.IsEmpty&&biased.Length!=y.Length)||
            residual.Overlaps(y)||post.Overlaps(y)||residual.Overlaps(raw)||residual.Overlaps(biased)||post.Overlaps(raw)||post.Overlaps(biased)||
            y.Overlaps(raw)||y.Overlaps(biased)||raw.Overlaps(biased))throw new ArgumentException("Nonlin output shape or alias.");
        if(MemoryMarshal.AsBytes(residual).Overlaps(qDebug)||MemoryMarshal.AsBytes(post).Overlaps(qDebug)||
            MemoryMarshal.AsBytes(y).Overlaps(qDebug)||MemoryMarshal.AsBytes(raw).Overlaps(qDebug)||MemoryMarshal.AsBytes(biased).Overlaps(qDebug))
            throw new ArgumentException("Nonlin debug alias.");
        var a=Measure(post);bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;Span<byte> q=stackalloc byte[ValueWidth];
        for(int r=0;r<rows;r++)
        {
            Quantize(post.Slice(r*ValueWidth,ValueWidth),q,a);
            if(!qDebug.IsEmpty)q.CopyTo(qDebug.Slice(r*ValueWidth,ValueWidth));
            for(int j=0;j<Width;j++)
            {
                float v=Raw(q,ow,osc,osum,j,a,legacy),u=v+ob[j];int i=r*Width+j;
                if(!raw.IsEmpty)raw[i]=v;if(!biased.IsEmpty)biased[i]=u;y[i]=residual[i]+u;
            }
        }
        return a;
    }
    internal (Quantization Input,Quantization Output) Run(ReadOnlySpan<float>x,ReadOnlySpan<float> probabilities,
        int time,int batch,Span<float> workspace,Span<float> y,PeelAttentionDotProfile profile,Diagnostics? d=null)
    {
        int rows=Rows(time,batch);CheckProb(probabilities,time,batch,HeadCount);Profile(profile);
        if(x.Length!=checked(rows*Width)||y.Length!=x.Length||workspace.Length!=Workspace(time,batch,Width)||x.Overlaps(workspace)||
           x.Overlaps(y)||probabilities.Overlaps(workspace)||probabilities.Overlaps(y)||workspace.Overlaps(y)||
           (d!=null&&(d.Rows!=rows||d.Width!=Width||d.Aliases(x)||d.Aliases(probabilities)||d.Aliases(workspace)||d.Aliases(y))))
            throw new ArgumentException("Nonlin run shape/alias.");
        var g=workspace.Slice(0,rows*ValueWidth);var pg=workspace.Slice(rows*ValueWidth);
        var inQ=Prepare(x,rows,g,pg,profile,d);
        Mix(g,pg,probabilities,time,batch,pg,d==null?default:d.Mix,ValueWidth);
        if(d!=null)pg.CopyTo(d.Post);
        var outQ=Output(x,pg,rows,y,profile,d==null?default:d.Q2,d==null?default:d.OutRaw,d==null?default:d.OutBias);
        return(inQ,outQ);
    }
}

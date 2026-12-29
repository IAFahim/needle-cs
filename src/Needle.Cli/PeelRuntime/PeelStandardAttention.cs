using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelStandardAttention
{
    internal const int C=192,H=4,HeadWidth=12,V=H*HeadWidth;
    internal readonly int Width;
    internal int HeadCount=>Width==512?8:H;
    internal int ValueWidth=>HeadCount*HeadWidth;
    private readonly sbyte[] wi,wo;
    private readonly float[] si,bi,so,bo;
    private readonly int[] sumi,sumo;
    internal int TensorPayload=>wi.Length+wo.Length+(si.Length+bi.Length+so.Length+bo.Length)*sizeof(float);
    internal int SumPayload=>(sumi.Length+sumo.Length)*sizeof(int);
    internal readonly record struct Quantization(float Scale,int Zero);
    private PeelStandardAttention(int width,sbyte[] wi,float[] si,float[] bi,sbyte[] wo,float[] so,float[] bo)
    {if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));Width=width;this.wi=wi;this.si=si;this.bi=bi;this.wo=wo;this.so=so;this.bo=bo;sumi=Sums(wi,si,bi,Width,ValueWidth);sumo=Sums(wo,so,bo,ValueWidth,Width);}
    internal static PeelStandardAttention LoadBranch(string dir,int layer,int branch)
    {
        (int width,string[] ids)=(layer,branch) switch {
            (0,0)=>(192,new[]{StandardDigest.IW,StandardDigest.IS,StandardDigest.IB,StandardDigest.OW,StandardDigest.OS,StandardDigest.OB}),
            (0,1)=>(192,new[]{PostMidDigest.IW,PostMidDigest.IS,PostMidDigest.IB,PostMidDigest.OW,PostMidDigest.OS,PostMidDigest.OB}),
            (1,0)=>(192,BlockAttentionDigest.att11),(1,1)=>(192,BlockAttentionDigest.att21),
            (2,0)=>(256,Stage1AttentionDigest.Att1),(2,1)=>(256,Stage1AttentionDigest.Att2),
            (3,0)=>(256,Stage1Layer1AttentionDigest.Att1),(3,1)=>(256,Stage1Layer1AttentionDigest.Att2),
            (4,0)=>(384,Stage2AttentionDigest.Att1),(4,1)=>(384,Stage2AttentionDigest.Att2),
            (5,0)=>(384,Stage2Layer1AttentionDigest.Att1),(5,1)=>(384,Stage2Layer1AttentionDigest.Att2),
            (6,0)=>(384,Stage2Layer2AttentionDigest.Att1),(6,1)=>(384,Stage2Layer2AttentionDigest.Att2),
            (7,0)=>(512,Stage3AttentionDigest.Att1),(7,1)=>(512,Stage3AttentionDigest.Att2),
            (8,0)=>(512,Stage3Layer1AttentionDigest.Att1),(8,1)=>(512,Stage3Layer1AttentionDigest.Att2),
            (9,0)=>(512,Stage3Layer2AttentionDigest.Att1),(9,1)=>(512,Stage3Layer2AttentionDigest.Att2),
            (10,0)=>(512,Stage3Layer3AttentionDigest.Att1),(10,1)=>(512,Stage3Layer3AttentionDigest.Att2),
            (11,0)=>(384,Stage4Layer0AttentionDigest.Att1),(11,1)=>(384,Stage4Layer0AttentionDigest.Att2),
            (12,0)=>(384,Stage4Layer1AttentionDigest.Att1),(12,1)=>(384,Stage4Layer1AttentionDigest.Att2),
            (13,0)=>(384,Stage4Layer2AttentionDigest.Att1),(13,1)=>(384,Stage4Layer2AttentionDigest.Att2),
            (14,0)=>(256,Stage5Layer0AttentionDigest.Att1),(14,1)=>(256,Stage5Layer0AttentionDigest.Att2),
            (15,0)=>(256,Stage5Layer1AttentionDigest.Att1),(15,1)=>(256,Stage5Layer1AttentionDigest.Att2),
            _=>throw new ArgumentOutOfRangeException(nameof(layer))};
        int values=(width==512?8:H)*HeadWidth;
        return new(width,ReadW(dir,"in.i8",width*values,ids[0]),ReadF(dir,"in.scale.f32",values,ids[1]),ReadF(dir,"in.bias.f32",values,ids[2]),
            ReadW(dir,"out.i8",values*width,ids[3]),ReadF(dir,"out.scale.f32",width,ids[4]),ReadF(dir,"out.bias.f32",width,ids[5]));
    }
    private static byte[] Read(string dir,string f,int n,string sha)
    {
        byte[] a=File.ReadAllBytes(Path.Combine(dir,f));
        if(a.Length!=n||!Convert.ToHexString(SHA256.HashData(a)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected authenticated standard affine tensor.");
        return a;
    }
    private static sbyte[] ReadW(string dir,string f,int n,string sha)
    {var a=Read(dir,f,n,sha);var w=new sbyte[n];Buffer.BlockCopy(a,0,w,0,n);return w;}
    private static float[] ReadF(string dir,string f,int n,string sha)
    {
        byte[] raw=Read(dir,f,n*4,sha);var a=new float[n];
        for(int i=0;i<n;i++)a[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return a;
    }
    private static int[] Sums(sbyte[] w,float[] s,float[] b,int input,int output)
    {
        if(w.Length!=input*output||s.Length!=output||b.Length!=output||(input&1)!=0)throw new InvalidDataException("Standard affine dimensions.");
        var sums=new int[output];
        for(int j=0;j<output;j++)
        {
            if(!float.IsFinite(s[j])||s[j]<=0||!float.IsFinite(b[j]))throw new InvalidDataException("Standard affine scale/bias.");
            int v=0;for(int k=0;k<input;k++){int a=w[j*input+k];if(a==-128)throw new InvalidDataException("Unexpected signed byte.");v+=a;}sums[j]=v;
        }
        return sums;
    }
    private static void ValidateProfile(PeelAttentionDotProfile p)
    {if(p!=PeelAttentionDotProfile.LegacySaturatingPairs&&p!=PeelAttentionDotProfile.ExactInt32)throw new ArgumentOutOfRangeException(nameof(p));}
    private static Quantization Measure(ReadOnlySpan<float> x)
    {
        float lo=0,hi=0;
        foreach(float v in x)
        {
            if(!float.IsFinite(v)||v< -32768f||v>32768f)throw new ArgumentException("Unrepresentable standard affine range.");
            lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);
        }
        float s=lo==hi?1f:(hi-lo)/255f;
        if(s<=0||!float.IsFinite(s))throw new ArgumentException("Invalid standard affine scale.");
        return new(s,(int)Math.Clamp(MathF.Round(-lo/s,MidpointRounding.ToEven),0f,255f));
    }
    private static void Pack(ReadOnlySpan<float> x,Span<byte> q,Quantization p)
    {for(int k=0;k<x.Length;k++)q[k]=(byte)Math.Clamp(MathF.Round(x[k]/p.Scale,MidpointRounding.ToEven)+p.Zero,0f,255f);}
    private static Quantization Project(ReadOnlySpan<float>x,int rows,int input,int output,
        sbyte[] w,float[] s,float[] b,int[] sums,Span<float> y,PeelAttentionDotProfile profile,
        Span<float> raw=default,Span<byte> debug=default)
    {
        ValidateProfile(profile);
        if(rows<1||x.Length!=checked(rows*input)||y.Length!=checked(rows*output)||
           (!raw.IsEmpty&&raw.Length!=y.Length)||(!debug.IsEmpty&&debug.Length!=x.Length)||
           x.Overlaps(y)||x.Overlaps(raw)||y.Overlaps(raw)||
           MemoryMarshal.AsBytes(x).Overlaps(debug)||MemoryMarshal.AsBytes(y).Overlaps(debug)||MemoryMarshal.AsBytes(raw).Overlaps(debug))
            throw new ArgumentException("Standard affine shape or alias.");
        Quantization p=Measure(x);bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;
        Span<byte> q=stackalloc byte[input];
        for(int r=0;r<rows;r++)
        {
            Pack(x.Slice(r*input,input),q,p);
            if(!debug.IsEmpty)q.CopyTo(debug.Slice(r*input,input));
            for(int j=0;j<output;j++)
            {
                int sum=0,wb=j*input;
                for(int k=0;k<input;k+=2)
                {int pair=q[k]*w[wb+k]+q[k+1]*w[wb+k+1];sum+=legacy?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;}
                sum-=p.Zero*sums[j];
                float v=(float)sum*(p.Scale*s[j]);int at=r*output+j;
                if(!raw.IsEmpty)raw[at]=v;y[at]=v+b[j];
            }
        }
        return p;
    }
    internal Quantization Input(ReadOnlySpan<float>x,int rows,Span<float> value,PeelAttentionDotProfile profile,
        Span<float> raw=default,Span<byte> debug=default)=>
        Project(x,rows,Width,ValueWidth,wi,si,bi,sumi,value,profile,raw,debug);
    internal Quantization Output(ReadOnlySpan<float>residual,ReadOnlySpan<float>mixed,int rows,
        Span<float> y,PeelAttentionDotProfile profile,Span<float> raw=default,Span<float> biased=default,Span<byte> debug=default)
    {
        if(rows<1||residual.Length!=checked(rows*Width)||y.Length!=residual.Length||mixed.Length!=checked(rows*ValueWidth)||
           (!biased.IsEmpty&&biased.Length!=y.Length)||residual.Overlaps(y)||residual.Overlaps(raw)||residual.Overlaps(biased)||
           mixed.Overlaps(biased)||y.Overlaps(biased)||raw.Overlaps(biased)||MemoryMarshal.AsBytes(residual).Overlaps(debug)||
           MemoryMarshal.AsBytes(biased).Overlaps(debug))throw new ArgumentException("Standard output/residual shape or alias.");
        foreach(float v in residual)if(!float.IsFinite(v))throw new ArgumentException("Invalid residual.");
        Quantization p=Project(mixed,rows,ValueWidth,Width,wo,so,bo,sumo,y,profile,raw,debug);
        if(!biased.IsEmpty)y.CopyTo(biased);
        for(int j=0;j<y.Length;j++)y[j]=residual[j]+y[j];
        return p;
    }
    private static int Rows(int t,int b)
    {if(t<1||t>3000||b<1)throw new ArgumentOutOfRangeException(nameof(t));return checked(t*b);}
    private static void Probability(ReadOnlySpan<float> p,int t,int b,int heads)
    {
        if((heads!=4&&heads!=8)||p.Length!=checked(checked(checked(heads*b)*t)*t))throw new ArgumentException("Original probability shape.");
        foreach(float v in p)if(!float.IsFinite(v)||v<0||v>1)throw new ArgumentException("Invalid shared probability.");
    }
    internal static void ReferenceMix(ReadOnlySpan<float> value,ReadOnlySpan<float> prob,int t,int b,Span<float> mixed,int heads=H)
    {
        Probability(prob,t,b,heads);int v=checked(heads*HeadWidth),rows=Rows(t,b),n=checked(rows*v);
        if(value.Length!=n||mixed.Length!=n||value.Overlaps(mixed)||prob.Overlaps(mixed))
            throw new ArgumentException("Standard self-attention mixing shape or alias.");
        foreach(float val in value)if(!float.IsFinite(val))throw new ArgumentException("Nonfinite value.");
        for(int q=0;q<t;q++)for(int j=0;j<b;j++)for(int h=0;h<heads;h++)
        {
            int po=((h*b+j)*t+q)*t;
            int at=(q*b+j)*v+h*HeadWidth;
            for(int d=0;d<HeadWidth;d++)
            {
                int offset=j*v+h*HeadWidth+d;float s;
                if(t==1)s=prob[po]*value[offset]+0f;
                else
                {
                    s=0f;
                    for(int begin=0;begin<t;begin+=1024)
                    {
                        int end=Math.Min(t,begin+1024);float acc=0f;
                        for(int k=begin;k<end;k++)acc=MathF.FusedMultiplyAdd(prob[po+k],value[k*b*v+offset],acc);
                        s=begin==0?acc:MathF.FusedMultiplyAdd(acc,1f,s);
                    }
                }
                mixed[at+d]=s;
            }
        }
    }
    internal static int Workspace(int t,int b,int width=C)
    {if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));return checked(Rows(t,b)*2*(width==512?8:H)*HeadWidth);}
    internal sealed class Diagnostics
    {
        internal readonly int Rows,Width;
        internal readonly byte[] Q1,Q2;
        internal readonly float[] InRaw,Value,Mixed,OutRaw,OutBias;
        internal Diagnostics(int rows,int width=C)
        {
            if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));Rows=rows;Width=width;int v=(width==512?8:H)*HeadWidth;Q1=new byte[rows*width];Q2=new byte[rows*v];
            InRaw=new float[rows*v];Value=new float[rows*v];Mixed=new float[rows*v];
            OutRaw=new float[rows*width];OutBias=new float[rows*width];
        }
        internal bool Aliases(ReadOnlySpan<float> x)=>x.Overlaps(InRaw)||x.Overlaps(Value)||x.Overlaps(Mixed)||x.Overlaps(OutRaw)||x.Overlaps(OutBias)||
            MemoryMarshal.AsBytes(x).Overlaps(Q1)||MemoryMarshal.AsBytes(x).Overlaps(Q2);
    }
    internal (Quantization Input,Quantization Output) Run(ReadOnlySpan<float>x,ReadOnlySpan<float>prob,int t,int b,
        Span<float>workspace,Span<float>y,PeelAttentionDotProfile profile,Diagnostics? d=null)
    {
        int rows=Rows(t,b),n=checked(rows*ValueWidth);
        Probability(prob,t,b,HeadCount);ValidateProfile(profile);
        if(x.Length!=checked(rows*Width)||y.Length!=x.Length||workspace.Length!=checked(n*2)||
           x.Overlaps(y)||x.Overlaps(workspace)||prob.Overlaps(y)||prob.Overlaps(workspace)||workspace.Overlaps(y)||
           (d!=null&&(d.Rows!=rows||d.Width!=Width||d.Aliases(x)||d.Aliases(prob)||d.Aliases(workspace)||d.Aliases(y))))
            throw new ArgumentException("Standard reference composition shape or alias.");
        Span<float> value=workspace.Slice(0,n),mixed=workspace.Slice(n,n);
        var a=Input(x,rows,value,profile,d==null?default:d.InRaw,d==null?default:d.Q1);
        if(d!=null)value.CopyTo(d.Value);
        ReferenceMix(value,prob,t,b,mixed,HeadCount);
        if(d!=null)mixed.CopyTo(d.Mixed);
        var z=Output(x,mixed,rows,y,profile,d==null?default:d.OutRaw,d==null?default:d.OutBias,d==null?default:d.Q2);
        return(a,z);
    }
}

using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelAttentionDotProfile { LegacySaturatingPairs, ExactInt32 }

internal sealed class PeelAttentionProjection
{
    internal const int PosWidth=48, TableRows=5999, MaxTime=3000;
    internal readonly int Width, Heads;
    internal int QkpWidth=>68*Heads;
    internal int PosOutputWidth=>4*Heads;
    internal int WeightPayload=>queryWeight.Length+positionWeight.Length+
        (queryScale.Length+queryBias.Length+positionScale.Length)*sizeof(float);
    internal int SumPayload=>(querySum.Length+positionSum.Length)*sizeof(int);
    internal int ScratchPayload=>Width;
    private readonly sbyte[] queryWeight,positionWeight;
    private readonly float[] queryScale,queryBias,positionScale;
    private readonly int[] querySum,positionSum;
    private readonly PositionBank table;

    internal readonly record struct Quantization(float Scale,int Zero);
    internal sealed class PositionBank
    {
        private readonly float[] data;
        private PositionBank(float[] data)=>this.data=data;
        internal static PositionBank Load(string dir)=>new(ReadFloats(dir,"position-table.f32",
            TableRows*PosWidth,LayerManifest.TableSha));
        internal ReadOnlySpan<float> View(int time)
        {
            if(time<1||time>MaxTime)throw new ArgumentOutOfRangeException(nameof(time));
            return data.AsSpan((3000-time)*PosWidth,(2*time-1)*PosWidth);
        }
    }

    private PeelAttentionProjection(PositionBank table, int width,int heads,sbyte[] qw,float[] qs,
        float[] qb,sbyte[] pw,float[] ps)
    {
        this.table=table;Width=width;Heads=heads;
        queryWeight=qw;queryScale=qs;queryBias=qb;positionWeight=pw;positionScale=ps;
        querySum=Sums(qw,qs,width,QkpWidth);positionSum=Sums(pw,ps,PosWidth,PosOutputWidth);
        if(queryBias.Length!=QkpWidth)throw new InvalidDataException("Invalid query bias.");
    }

    internal static PeelAttentionProjection Load(string dir,PositionBank table,int layer)
    {
        ArgumentNullException.ThrowIfNull(table);
        if((uint)layer>=(uint)LayerManifest.Layers.Length)throw new ArgumentOutOfRangeException(nameof(layer));
        var e=LayerManifest.Layers[layer];int q=68*e.Heads,p=4*e.Heads;
        string prefix="layer-"+layer.ToString("D2")+"-";
        return new(table,e.Width,e.Heads,
            ReadWeights(dir,prefix+"qw.i8",e.Width*q,e.QW),
            ReadFloats(dir,prefix+"qs.f32",q,e.QS),
            ReadFloats(dir,prefix+"qb.f32",q,e.QB),
            ReadWeights(dir,prefix+"pw.i8",PosWidth*p,e.PW),
            ReadFloats(dir,prefix+"ps.f32",p,e.PS));
    }

    private static byte[] Read(string dir,string name,int count,string sha)
    {
        byte[] data=File.ReadAllBytes(Path.Combine(dir,name));
        if(data.Length!=count||!Convert.ToHexString(SHA256.HashData(data)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned projection tensor "+name);
        return data;
    }
    private static sbyte[] ReadWeights(string dir,string name,int count,string sha)
    {
        byte[] raw=Read(dir,name,count,sha);var w=new sbyte[count];
        Buffer.BlockCopy(raw,0,w,0,count);return w;
    }
    private static float[] ReadFloats(string dir,string name,int count,string sha)
    {
        byte[] raw=Read(dir,name,checked(count*sizeof(float)),sha);var f=new float[count];
        for(int i=0;i<count;++i)
        {
            f[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
            if(!float.IsFinite(f[i]))throw new InvalidDataException("Nonfinite tensor.");
        }
        return f;
    }
    private static int[] Sums(sbyte[] weights,float[] scales,int input,int output)
    {
        if(weights.Length!=input*output||scales.Length!=output||(input&1)!=0)
            throw new InvalidDataException("Invalid int8 matrix shape.");
        var sums=new int[output];
        for(int j=0;j<output;++j)
        {
            if(scales[j]<=0||!float.IsFinite(scales[j]))throw new InvalidDataException("Invalid weight scale.");
            int sum=0;
            for(int k=0;k<input;k++)
            {
                int w=weights[j*input+k];
                if(w==-128)throw new InvalidDataException("Unexpected weight.");
                sum+=w;
            }
            sums[j]=sum;
        }
        return sums;
    }
    private (int Rows,int PosRows) Validate(int time,int batch,Span<float> qkp,Span<float> pos,
        PeelAttentionDotProfile profile,Span<float> raw)
    {
        if(time<1||time>MaxTime||batch<1)throw new ArgumentOutOfRangeException(nameof(time));
        if(profile!=PeelAttentionDotProfile.LegacySaturatingPairs&&profile!=PeelAttentionDotProfile.ExactInt32)
            throw new ArgumentOutOfRangeException(nameof(profile));
        int r=checked(time*batch),p=2*time-1;
        if(qkp.Length!=checked(r*QkpWidth)||pos.Length!=checked(p*PosOutputWidth)||
            (!raw.IsEmpty&&raw.Length!=qkp.Length))
            throw new ArgumentException("Invalid projection output shape.");
        if(qkp.Overlaps(pos)||raw.Overlaps(qkp)||raw.Overlaps(pos))
            throw new ArgumentException("Projection outputs must be disjoint.");
        return (r,p);
    }
    private static Quantization Measure(ReadOnlySpan<float> x)
    {
        float lo=0f,hi=0f;
        foreach(float a in x)
        {
            if(!float.IsFinite(a)||a< -32768f||a>32768f)
                throw new ArgumentException("Projection input must be finite and bounded.");
            lo=MathF.Min(lo,a);hi=MathF.Max(hi,a);
        }
        float scale=lo==hi?1f:(hi-lo)/255f;
        if(!float.IsFinite(scale)||scale<=0f)throw new ArgumentException("Invalid dynamic scale.");
        int z=(int)Math.Clamp(MathF.Round(-lo/scale,MidpointRounding.ToEven),0f,255f);
        return new(scale,z);
    }
    private static void CheckQuant(Quantization q)
    {
        if(!float.IsFinite(q.Scale)||q.Scale<=0||q.Scale>65536f/255f||(uint)q.Zero>255u)
            throw new ArgumentException("Invalid shared affine quantization.");
    }
    private static void Quantize(ReadOnlySpan<float> x,Span<byte> q,Quantization a)
    {
        for(int k=0;k<x.Length;k++)
            q[k]=(byte)Math.Clamp(MathF.Round(x[k]/a.Scale,MidpointRounding.ToEven)+a.Zero,0f,255f);
    }
    private static void Row(ReadOnlySpan<byte> q,sbyte[] w,float[] scale,int[] sums,float[]? bias,
        Quantization a,PeelAttentionDotProfile profile,Span<float> output,Span<float> raw)
    {
        int width=q.Length;
        bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;
        for(int j=0;j<output.Length;j++)
        {
            int b=j*width,sum=0;
            for(int k=0;k<width;k+=2)
            {
                int pair=q[k]*w[b+k]+q[k+1]*w[b+k+1];
                sum+=legacy?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
            }
            sum-=a.Zero*sums[j];
            float value=(float)sum*(a.Scale*scale[j]);
            if(!raw.IsEmpty)raw[j]=value;
            output[j]=bias==null?value:value+bias[j];
        }
    }
    private static void RejectInputOverlap(ReadOnlySpan<byte> input, Span<float> a,Span<float> b,Span<float> c)
    {
        if(input.Overlaps(MemoryMarshal.AsBytes(a))||input.Overlaps(MemoryMarshal.AsBytes(b))||
            input.Overlaps(MemoryMarshal.AsBytes(c)))throw new ArgumentException("Projection inputs must not alias outputs.");
    }
    internal (Quantization Input,Quantization Position) Run(ReadOnlySpan<float> x,int time,int batch,
        Span<float> qkp,Span<float> pos,PeelAttentionDotProfile profile,Span<float> raw=default,
        Span<byte> qDebug=default,Span<byte> pDebug=default)
    {
        var (r,p)=Validate(time,batch,qkp,pos,profile,raw);
        ReadOnlySpan<float> slice=table.View(time);
        if(x.Length!=checked(r*Width)||(!qDebug.IsEmpty&&qDebug.Length!=x.Length)||
           (!pDebug.IsEmpty&&pDebug.Length!=slice.Length))
            throw new ArgumentException("Invalid input or diagnostic shape.");
        var xBytes=MemoryMarshal.AsBytes(x);
        RejectInputOverlap(xBytes,qkp,pos,raw);RejectInputOverlap(qDebug,qkp,pos,raw);
        RejectInputOverlap(pDebug,qkp,pos,raw);
        if(qDebug.Overlaps(pDebug)||xBytes.Overlaps(qDebug)||xBytes.Overlaps(pDebug))
            throw new ArgumentException("Projection diagnostics must be disjoint.");
        var qa=Measure(x);var pa=Measure(slice);
        Span<byte> scratch=stackalloc byte[Width];
        for(int i=0;i<r;i++)
        {
            Quantize(x.Slice(i*Width,Width),scratch,qa);
            if(!qDebug.IsEmpty)scratch.CopyTo(qDebug.Slice(i*Width,Width));
            Row(scratch,queryWeight,queryScale,querySum,queryBias,qa,profile,
                qkp.Slice(i*QkpWidth,QkpWidth),raw.IsEmpty?default:raw.Slice(i*QkpWidth,QkpWidth));
        }
        Span<byte> pScratch=scratch.Slice(0,PosWidth);
        for(int i=0;i<p;i++)
        {
            Quantize(slice.Slice(i*PosWidth,PosWidth),pScratch,pa);
            if(!pDebug.IsEmpty)pScratch.CopyTo(pDebug.Slice(i*PosWidth,PosWidth));
            Row(pScratch,positionWeight,positionScale,positionSum,null,pa,profile,
                pos.Slice(i*PosOutputWidth,PosOutputWidth),default);
        }
        return (qa,pa);
    }
    internal void RunQuantized(ReadOnlySpan<byte> q,Quantization qa,ReadOnlySpan<byte> pq,Quantization pa,
        int time,int batch,Span<float> qkp,Span<float> pos,PeelAttentionDotProfile profile,Span<float> raw=default)
    {
        var (r,p)=Validate(time,batch,qkp,pos,profile,raw);
        if(q.Length!=checked(r*Width)||pq.Length!=checked(p*PosWidth))
            throw new ArgumentException("Invalid prequantized tensor shape.");
        CheckQuant(qa);CheckQuant(pa);RejectInputOverlap(q,qkp,pos,raw);RejectInputOverlap(pq,qkp,pos,raw);
        for(int i=0;i<r;i++)
            Row(q.Slice(i*Width,Width),queryWeight,queryScale,querySum,queryBias,qa,profile,
                qkp.Slice(i*QkpWidth,QkpWidth),raw.IsEmpty?default:raw.Slice(i*QkpWidth,QkpWidth));
        for(int i=0;i<p;i++)
            Row(pq.Slice(i*PosWidth,PosWidth),positionWeight,positionScale,positionSum,null,pa,profile,
                pos.Slice(i*PosOutputWidth,PosOutputWidth),default);
    }
}

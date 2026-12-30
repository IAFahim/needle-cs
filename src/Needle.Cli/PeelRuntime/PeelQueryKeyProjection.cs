using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelQueryKeyProjection
{
    internal readonly int Width,Heads;
    internal int PackedWidth=>68*Heads;
    internal int Payload=>weight.Length+(scale.Length+bias.Length+sum.Length)*sizeof(float);
    private readonly sbyte[] weight;
    private readonly float[] scale,bias;
    private readonly int[] sum;
    internal readonly record struct Quantization(float Scale,int Zero);
    private PeelQueryKeyProjection(int width,int heads,sbyte[] w,float[] s,float[] b)
    {
        Width=width;Heads=heads;weight=w;scale=s;bias=b;
        if(w.Length!=width*PackedWidth||s.Length!=PackedWidth||b.Length!=PackedWidth||(width&1)!=0)
            throw new InvalidDataException("QKP matrix shape.");
        sum=new int[PackedWidth];
        for(int j=0;j<PackedWidth;j++)
        {
            if(!float.IsFinite(s[j])||s[j]<=0||!float.IsFinite(b[j]))throw new InvalidDataException("QKP parameters.");
            int a=0;
            for(int k=0;k<Width;k++)
            {int v=w[j*Width+k];if(v==-128)throw new InvalidDataException("QKP int8 weight.");a+=v;}
            sum[j]=a;
        }
    }
    internal static PeelQueryKeyProjection Load(string originalDir,int layer)
    {
        if((uint)layer>=(uint)LayerManifest.Layers.Length)throw new ArgumentOutOfRangeException(nameof(layer));
        var e=LayerManifest.Layers[layer];string prefix="layer-"+layer.ToString("D2")+"-";int o=e.Heads*68;
        byte[] raw=Read(originalDir,prefix+"qw.i8",e.Width*o,e.QW);var w=new sbyte[raw.Length];
        Buffer.BlockCopy(raw,0,w,0,w.Length);
        return new(e.Width,e.Heads,w,Floats(originalDir,prefix+"qs.f32",o,e.QS),Floats(originalDir,prefix+"qb.f32",o,e.QB));
    }
    private static byte[] Read(string dir,string f,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(dir,f));
        if(raw.Length!=count||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Pinned QKP tensor identity.");
        return raw;
    }
    private static float[] Floats(string dir,string f,int count,string sha)
    {
        byte[] raw=Read(dir,f,count*4,sha);var a=new float[count];
        for(int i=0;i<count;i++)a[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return a;
    }
    private void Validate(int rows,int n,Span<float> output,PeelAttentionDotProfile profile,Span<float> raw)
    {
        if(rows<1||n!=checked(rows*Width)||output.Length!=checked(rows*PackedWidth)||
            (!raw.IsEmpty&&raw.Length!=output.Length)||raw.Overlaps(output))
            throw new ArgumentException("QKP input/output shape or alias.");
        if(profile!=PeelAttentionDotProfile.LegacySaturatingPairs&&profile!=PeelAttentionDotProfile.ExactInt32)
            throw new ArgumentOutOfRangeException(nameof(profile));
    }
    private static Quantization Measure(ReadOnlySpan<float> input)
    {
        float lo=0f,hi=0f;
        foreach(float v in input)
        {
            if(!float.IsFinite(v)||v< -32768f||v>32768f)throw new ArgumentException("QKP input range.");
            lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);
        }
        float s=lo==hi?1f:(hi-lo)/255f;
        if(s<=0f||!float.IsFinite(s))throw new ArgumentException("QKP scale.");
        return new(s,(int)Math.Clamp(MathF.Round(-lo/s,MidpointRounding.ToEven),0f,255f));
    }
    private static void CheckQuantization(Quantization q)
    {if(q.Scale<=0f||!float.IsFinite(q.Scale)||q.Scale>65536f/255f||(uint)q.Zero>255u)throw new ArgumentException("Invalid shared QKP DQL.");}
    private void Row(ReadOnlySpan<byte> q,Quantization a,PeelAttentionDotProfile profile,Span<float> output,Span<float> raw)
    {
        bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;
        for(int j=0;j<PackedWidth;j++)
        {
            int b=j*Width,total=0;
            for(int k=0;k<Width;k+=2)
            {
                int pair=q[k]*weight[b+k]+q[k+1]*weight[b+k+1];
                total+=legacy?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
            }
            total-=a.Zero*sum[j];
            float v=(float)total*(a.Scale*scale[j]);
            if(!raw.IsEmpty)raw[j]=v;
            output[j]=v+bias[j];
        }
    }
    private static void NoAlias(ReadOnlySpan<byte> input,Span<float> output,Span<float> raw)
    {
        if(input.Overlaps(MemoryMarshal.AsBytes(output))||input.Overlaps(MemoryMarshal.AsBytes(raw)))
            throw new ArgumentException("QKP input/output alias.");
    }
    internal Quantization Run(ReadOnlySpan<float> x,int rows,Span<float> output,PeelAttentionDotProfile profile,
        Span<float> raw=default,Span<byte> debug=default)
    {
        Validate(rows,x.Length,output,profile,raw);var xb=MemoryMarshal.AsBytes(x);
        NoAlias(xb,output,raw);NoAlias(debug,output,raw);
        if((!debug.IsEmpty&&debug.Length!=x.Length)||xb.Overlaps(debug))throw new ArgumentException("QKP diagnostic shape/alias.");
        var a=Measure(x);Span<byte> q=stackalloc byte[Width];
        for(int r=0;r<rows;r++)
        {
            ReadOnlySpan<float> row=x.Slice(r*Width,Width);
            for(int k=0;k<Width;k++)q[k]=(byte)Math.Clamp(MathF.Round(row[k]/a.Scale,MidpointRounding.ToEven)+a.Zero,0f,255f);
            if(!debug.IsEmpty)q.CopyTo(debug.Slice(r*Width,Width));
            Row(q,a,profile,output.Slice(r*PackedWidth,PackedWidth),raw.IsEmpty?default:raw.Slice(r*PackedWidth,PackedWidth));
        }
        return a;
    }
    internal void RunQuantized(ReadOnlySpan<byte> q,Quantization a,int rows,Span<float> output,PeelAttentionDotProfile profile,Span<float> raw=default)
    {
        Validate(rows,q.Length,output,profile,raw);CheckQuantization(a);NoAlias(q,output,raw);
        for(int r=0;r<rows;r++)Row(q.Slice(r*Width,Width),a,profile,output.Slice(r*PackedWidth,PackedWidth),
            raw.IsEmpty?default:raw.Slice(r*PackedWidth,PackedWidth));
    }
}

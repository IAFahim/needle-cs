using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelCompactPositionalProjection
{
    private const int K=48;
    private readonly PeelCompactPositionBank bank;
    private readonly sbyte[] weights;
    private readonly float[] scales;
    private readonly int[] sums;
    internal readonly int OutputWidth;
    internal int WeightPayload=>weights.Length+scales.Length*sizeof(float);
    internal int SumPayload=>sums.Length*sizeof(int);
    internal const int StackScratchPayload=48;
    private PeelCompactPositionalProjection(PeelCompactPositionBank bank,sbyte[] weights,float[] scales)
    {
        this.bank=bank;this.weights=weights;this.scales=scales;OutputWidth=scales.Length;sums=new int[OutputWidth];
        if(OutputWidth!=16&&OutputWidth!=32||weights.Length!=K*OutputWidth)throw new InvalidDataException("Positional affine shape.");
        for(int j=0;j<OutputWidth;j++)
        {
            if(!float.IsFinite(scales[j])||scales[j]<=0)throw new InvalidDataException("Invalid position scale.");
            int sum=0;
            for(int k=0;k<K;k++)
            {
                int w=weights[j*K+k];if(w==-128)throw new InvalidDataException("Unexpected position weight.");sum+=w;
            }
            sums[j]=sum;
        }
    }
    internal static PeelCompactPositionalProjection Load(string originalDir,PeelCompactPositionBank bank,int layer)
    {
        ArgumentNullException.ThrowIfNull(bank);
        if((uint)layer>=(uint)LayerManifest.Layers.Length)throw new ArgumentOutOfRangeException(nameof(layer));
        var e=LayerManifest.Layers[layer];int o=4*e.Heads;
        string prefix="layer-"+layer.ToString("D2")+"-";
        byte[] raw=Read(originalDir,prefix+"pw.i8",K*o,e.PW);
        var w=new sbyte[raw.Length];Buffer.BlockCopy(raw,0,w,0,raw.Length);
        raw=Read(originalDir,prefix+"ps.f32",o*4,e.PS);var sc=new float[o];
        for(int j=0;j<o;j++)sc[j]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(j*4,4)));
        return new(bank,w,sc);
    }
    private static byte[] Read(string dir,string f,int n,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(dir,f));
        if(raw.Length!=n||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned positional affine tensor "+f);
        return raw;
    }
    internal PeelCompactPositionBank.Quantization Run(int time,Span<float> output,PeelAttentionDotProfile profile,Span<byte> debug=default)
    {
        if(profile!=PeelAttentionDotProfile.LegacySaturatingPairs&&profile!=PeelAttentionDotProfile.ExactInt32)
            throw new ArgumentOutOfRangeException(nameof(profile));
        var cursor=bank.Open(time);int rows=cursor.Remaining;
        if(output.Length!=rows*OutputWidth||(!debug.IsEmpty&&debug.Length!=rows*K)||
           debug.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid positional output/debug shape or alias.");
        var quant=cursor.Parameters;bool legacy=profile==PeelAttentionDotProfile.LegacySaturatingPairs;
        Span<byte> q=stackalloc byte[K];
        for(int r=0;r<rows;r++)
        {
            cursor.CopyNext(q);
            if(!debug.IsEmpty)q.CopyTo(debug.Slice(r*K,K));
            for(int j=0;j<OutputWidth;j++)
            {
                int w=j*K,sum=0;
                for(int k=0;k<K;k+=2)
                {
                    int pair=q[k]*weights[w+k]+q[k+1]*weights[w+k+1];
                    sum+=legacy?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
                }
                sum-=quant.Zero*sums[j];
                output[r*OutputWidth+j]=(float)sum*(quant.Scale*scales[j]);
            }
        }
        return quant;
    }
}

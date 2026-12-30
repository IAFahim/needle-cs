using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelCompactPositionBank
{
    internal const int Width=48,Rows=5999,MaxTime=3000;
    private const int HeaderBytes=20,BaseBytes=Rows*Width;
    private readonly byte[] blob;
    private readonly Range[] ranges;
    private readonly record struct Range(int MinTime,int MaxTime,int ScaleBits,int Zero,int PatchOffset,int Count);
    internal readonly record struct Quantization(float Scale,int Zero);
    internal int PayloadBytes=>blob.Length+ranges.Length*Unsafe.SizeOf<Range>();
    internal int BlobBytes=>blob.Length;
    internal int RangeCount=>ranges.Length;
    private PeelCompactPositionBank(byte[] blob,Range[] ranges){this.blob=blob;this.ranges=ranges;}
    internal static PeelCompactPositionBank Load(string file)
    {
        byte[] b=File.ReadAllBytes(file);
        if(b.Length!=293045||!Convert.ToHexString(SHA256.HashData(b)).Equals(CompactDigest.BlobSha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected compact position table identity.");
        if(b[0]!=(byte)'P'||b[1]!=(byte)'C'||b[2]!=(byte)'T'||b[3]!=(byte)'1'||
           I32(b,4)!=Rows||I32(b,8)!=Width||I32(b,12)!=9||I32(b,16)!=BaseBytes)
            throw new InvalidDataException("Unexpected compact position dimensions.");
        var ranges=new Range[9];int p=HeaderBytes+BaseBytes,previous=0;int patchCount=0;
        for(int k=0;k<ranges.Length;k++)
        {
            if(p>b.Length-20)throw new InvalidDataException("Truncated position range.");
            int u=I32(b,p),v=I32(b,p+4),bits=I32(b,p+8),zero=I32(b,p+12),n=I32(b,p+16);p+=20;
            float s=BitConverter.Int32BitsToSingle(bits);
            if(u!=previous+1||v<u||v>MaxTime||!float.IsFinite(s)||s<=0f||(uint)zero>255u||
               n<0||n>(b.Length-p)/3)
                throw new InvalidDataException("Invalid position range.");
            int maxBytes=checked((2*v-1)*Width),last=-1;
            int baseStart=HeaderBytes+(MaxTime-v)*Width;
            for(int i=0;i<n;i++)
            {
                int off=U16(b,p+2*i);
                if(off<=last||off>=maxBytes||b[p+2*n+i]==b[baseStart+off])
                    throw new InvalidDataException("Invalid sparse position patch.");
                last=off;
            }
            ranges[k]=new(u,v,bits,zero,p,n);
            p+=3*n;patchCount+=n;previous=v;
        }
        if(previous!=MaxTime||p!=b.Length||ranges[^1].Count!=0||patchCount!=1631)
            throw new InvalidDataException("Incomplete compact position ranges.");
        return new(b,ranges);
    }
    private static int I32(byte[] b,int p)=>BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(p,4));
    private static int U16(byte[] b,int p)=>BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(p,2));

    internal Cursor Open(int time)
    {
        if(time<1||time>MaxTime)throw new ArgumentOutOfRangeException(nameof(time));
        for(int i=0;i<ranges.Length;i++)
            if(time<=ranges[i].MaxTime)return new Cursor(this,i,time);
        throw new InvalidDataException("No position range.");
    }

    internal struct Cursor
    {
        private readonly PeelCompactPositionBank bank;
        private readonly int rangeIndex;
        private int relativeOffset,patch,remaining;
        internal Cursor(PeelCompactPositionBank bank,int rangeIndex,int time)
        {
            this.bank=bank;this.rangeIndex=rangeIndex;
            Range r=bank.ranges[rangeIndex];
            relativeOffset=(r.MaxTime-time)*Width;
            remaining=2*time-1;
            int lo=0,hi=r.Count;
            while(lo<hi)
            {
                int mid=(lo+hi)>>1;
                if(U16(bank.blob,r.PatchOffset+2*mid)<relativeOffset)lo=mid+1;else hi=mid;
            }
            patch=lo;
        }
        internal int Remaining=>remaining;
        internal int MaxRangeTime=>bank.ranges[rangeIndex].MaxTime;
        internal Quantization Parameters
        {
            get {var r=bank.ranges[rangeIndex];return new(BitConverter.Int32BitsToSingle(r.ScaleBits),r.Zero);}
        }
        internal void CopyNext(Span<byte> row)
        {
            if(row.Length!=Width||remaining<=0)throw new ArgumentException("Invalid position cursor row/lifetime.");
            Range r=bank.ranges[rangeIndex];
            int baseStart=HeaderBytes+(MaxTime-r.MaxTime)*Width+relativeOffset;
            bank.blob.AsSpan(baseStart,Width).CopyTo(row);
            int end=relativeOffset+Width;
            while(patch<r.Count)
            {
                int i=U16(bank.blob,r.PatchOffset+2*patch);
                if(i>=end)break;
                row[i-relativeOffset]=bank.blob[r.PatchOffset+2*r.Count+patch];
                patch++;
            }
            relativeOffset=end;remaining--;
        }
    }
}

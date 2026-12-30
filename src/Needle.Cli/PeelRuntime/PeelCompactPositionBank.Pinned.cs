using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelCompactPositionBank
{
    private readonly record struct DirectRange(int Min,int Max,float Scale,int Zero);

    internal static PeelCompactPositionBank CreatePinned(PeelPinnedModelTensors table)
    {
        var a=PeelDirectTensorLayouts.Floats(table,"shared_0","c47096c5d216fe422f180183f54258f3b8087e3bb93a9284fe87390ab0b4fda5",Rows,Width);
        float lo=0f,hi=0f;
        var intervals=new List<DirectRange>(9);
        void Expand(int row)
        {
            for(int k=0;k<Width;k++)
            {
                float v=a[row*Width+k];lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);
            }
        }
        for(int t=1;t<=MaxTime;t++)
        {
            if(t==1)Expand(2999);
            else{Expand(MaxTime-t);Expand(MaxTime-2+t);}
            float scale=hi==lo?1f:(hi-lo)/255f;
            int zero=(int)Math.Clamp(MathF.Round(-lo/scale,MidpointRounding.ToEven),0f,255f);
            if(!float.IsFinite(scale)||scale<=0f)throw new InvalidDataException("Invalid direct position scale.");
            if(intervals.Count>0)
            {
                DirectRange r=intervals[^1];
                if(BitConverter.SingleToInt32Bits(r.Scale)==BitConverter.SingleToInt32Bits(scale)&&r.Zero==zero)
                {intervals[^1]=new(r.Min,t,scale,zero);continue;}
            }
            intervals.Add(new(t,t,scale,zero));
        }
        if(intervals.Count!=9)throw new InvalidDataException("Unexpected direct position interval count.");
        byte[] b=new byte[293045];
        b[0]=(byte)'P';b[1]=(byte)'C';b[2]=(byte)'T';b[3]=(byte)'1';
        void Put(int offset,int value)=>BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(offset,4),value);
        Put(4,Rows);Put(8,Width);Put(12,intervals.Count);Put(16,BaseBytes);
        static byte Q(float v,float scale,int zero)=>(byte)Math.Clamp(MathF.Round(v/scale,MidpointRounding.ToEven)+zero,0f,255f);
        DirectRange last=intervals[^1];
        for(int i=0;i<a.Length;i++)b[HeaderBytes+i]=Q(a[i],last.Scale,last.Zero);
        int p=HeaderBytes+BaseBytes,total=0;
        var result=new Range[intervals.Count];
        for(int k=0;k<intervals.Count;k++)
        {
            DirectRange r=intervals[k];
            int start=(MaxTime-r.Max)*Width,n=(2*r.Max-1)*Width;
            var offsets=new List<ushort>();var values=new List<byte>();
            for(int i=0;i<n;i++)
            {
                byte q=Q(a[start+i],r.Scale,r.Zero);
                if(q==b[HeaderBytes+start+i])continue;
                if(i>ushort.MaxValue)throw new InvalidDataException("Unexpected wide direct position patch.");
                offsets.Add((ushort)i);values.Add(q);
            }
            int count=offsets.Count;
            if(p> b.Length-20-checked(3*count))throw new InvalidDataException("Unexpected direct compact size.");
            int bits=BitConverter.SingleToInt32Bits(r.Scale);
            Put(p,r.Min);Put(p+4,r.Max);Put(p+8,bits);Put(p+12,r.Zero);Put(p+16,count);p+=20;
            result[k]=new(r.Min,r.Max,bits,r.Zero,p,count);
            for(int i=0;i<count;i++)BinaryPrimitives.WriteUInt16LittleEndian(b.AsSpan(p+2*i,2),offsets[i]);
            for(int i=0;i<count;i++)b[p+2*count+i]=values[i];
            p+=3*count;total+=count;
        }
        if(p!=b.Length||total!=1631||result[^1].Count!=0||last.Max!=MaxTime)
            throw new InvalidDataException("Incomplete direct compact position representation.");
        PeelDirectTensorLayouts.Verify(b,CompactDigest.BlobSha,"original shared_0 compact position");
        return new PeelCompactPositionBank(b,result);
    }
}

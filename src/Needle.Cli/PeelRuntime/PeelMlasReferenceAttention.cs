using System;

namespace Needle.Experimental.Peel;

internal static class PeelMlasReferenceAttention
{
    private static float F(int bits)=>BitConverter.Int32BitsToSingle(bits);
    private static readonly float ExpLower=F(unchecked((int)0xc2b0c0a5));
    private static readonly float Log2Reciprocal=F(0x3fb8aa3b),Log2High=F(unchecked((int)0xbf317200)),Log2Low=F(unchecked((int)0xb5bfbe8e));
    private static readonly float E0=F(0x3ab4a000),E1=F(0x3c092f6e),E2=F(0x3d2aadad),E3=F(0x3e2aaa28),E4=F(0x3efffffb);
    private const float RoundingMagic=12582912f;
    private const int HeadDim=32,PosDim=4;
    internal const int SumScratchBytes=8*sizeof(float);
    private static float Dot(ReadOnlySpan<float> a,ReadOnlySpan<float> b,bool m1)
    {
        float s=0f;
        if(m1)
        {
            for(int d=0;d<a.Length;d+=4)
            {
                float group=a[d]*b[d];
                group+=a[d+1]*b[d+1];
                group+=a[d+2]*b[d+2];
                group+=a[d+3]*b[d+3];
                s=group+s;
            }
        }
        else
            for(int d=0;d<a.Length;d++)s=MathF.FusedMultiplyAdd(a[d],b[d],s);
        return s;
    }
    private static float ReferenceExp(float input,float negativeMaximum)
    {
        float x=input+negativeMaximum;
        if(x<ExpLower)x=ExpLower;
        float biased=MathF.FusedMultiplyAdd(x,Log2Reciprocal,RoundingMagic);
        float m=biased-RoundingMagic;
        x=MathF.FusedMultiplyAdd(m,Log2High,x);
        x=MathF.FusedMultiplyAdd(m,Log2Low,x);
        float e=F(unchecked((BitConverter.SingleToInt32Bits(biased)<<23)+0x3f800000));
        float p=MathF.FusedMultiplyAdd(E0,x,E1);
        p=MathF.FusedMultiplyAdd(p,x,E2);p=MathF.FusedMultiplyAdd(p,x,E3);
        p=MathF.FusedMultiplyAdd(p,x,E4);p=MathF.FusedMultiplyAdd(p,x,1f);
        p=MathF.FusedMultiplyAdd(p,x,1f);
        return p*e;
    }
    private static void Normalize(Span<float> row)
    {
        float max=float.NegativeInfinity;
        foreach(float v in row)max=MathF.Max(max,v);
        Span<float> accum=stackalloc float[8];accum.Clear();
        float negative=-max;
        for(int i=0;i<row.Length;i++)
        {
            float e=ReferenceExp(row[i],negative);row[i]=e;
            accum[i&7]+=e;
        }
        float low=(accum[0]+accum[1])+(accum[2]+accum[3]);
        float high=(accum[4]+accum[5])+(accum[6]+accum[7]);
        float scale=1f/(high+low);
        for(int i=0;i<row.Length;i++)row[i]*=scale;
    }
    internal static void NormalizeRowsInPlace(Span<float> scores,int width)
    {
        if(width<1||scores.Length%width!=0)throw new ArgumentException("Reference softmax rows.");
        foreach(float v in scores)if(!float.IsFinite(v))throw new ArgumentException("Reference softmax finite inputs.");
        for(int i=0;i<scores.Length;i+=width)Normalize(scores.Slice(i,width));
    }
    internal static void Compute(ReadOnlySpan<float> qkp,ReadOnlySpan<float> pos,ReadOnlySpan<byte> mask,
        int t,int b,int h,Span<float> p,Span<float> content=default,Span<float> relative=default,Span<float> logits=default)
    {
        if(t<1||t>3000||b<1||h<1)throw new ArgumentOutOfRangeException(nameof(t));
        int qStride=checked(h*(2*HeadDim+PosDim)),pStride=checked(h*PosDim);
        int n=checked(checked(checked(h*b)*t)*t),qN=checked(checked(t*b)*qStride),posN=checked((2*t-1)*pStride);
        if(qkp.Length!=qN||pos.Length!=posN||mask.Length!=checked(t*b)||p.Length!=n||
           (!content.IsEmpty&&content.Length!=n)||(!relative.IsEmpty&&relative.Length!=n)||(!logits.IsEmpty&&logits.Length!=n))
            throw new ArgumentException("Reference attention shapes.");
        foreach(byte v in mask)if(v>1)throw new ArgumentException("Reference mask.");
        NoAlias(qkp,p,content,relative,logits);NoAlias(pos,p,content,relative,logits);
        NoAlias(p,content,relative,logits,default);NoAlias(content,relative,logits,default,default);NoAlias(relative,logits,default,default,default);
        bool contentM1=t==1,relativeM1=t==1;
        for(int head=0;head<h;head++)for(int batch=0;batch<b;batch++)for(int q=0;q<t;q++)
        {
            int row=((head*b+batch)*t+q)*t,baseQ=(q*b+batch)*qStride;
            int qi=baseQ+head*HeadDim,pi=baseQ+2*h*HeadDim+head*PosDim;
            for(int k=0;k<t;k++)
            {
                bool pad=mask[batch*t+k]!=0;float c=0f,r=0f;
                if(!pad||!content.IsEmpty)c=Dot(qkp.Slice(qi,HeadDim),qkp.Slice((k*b+batch)*qStride+h*HeadDim+head*HeadDim,HeadDim),contentM1);
                if(!pad||!relative.IsEmpty)r=Dot(qkp.Slice(pi,PosDim),pos.Slice((t-1-q+k)*pStride+head*PosDim,PosDim),relativeM1);
                int i=row+k;
                if(!content.IsEmpty)content[i]=c;if(!relative.IsEmpty)relative[i]=r;
                float score=pad?-1000f:c+r;if(!logits.IsEmpty)logits[i]=score;p[i]=score;
            }
            Normalize(p.Slice(row,t));
        }
    }
    private static void NoAlias(ReadOnlySpan<float>x,Span<float>a,Span<float>b,Span<float>c,Span<float>d)
    {if(x.Overlaps(a)||x.Overlaps(b)||x.Overlaps(c)||x.Overlaps(d))throw new ArgumentException("Reference attention alias.");}
}

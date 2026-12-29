using System;

namespace Needle.Experimental.Peel;

internal static class PeelMlasReferenceConv
{
    private static float F(int b)=>BitConverter.Int32BitsToSingle(b);
    internal static float Logistic(float x)
    {
        x=MathF.Min(18f,MathF.Max(-18f,x));
        float xx=x*x;
        float p=MathF.FusedMultiplyAdd(xx,4.37031012579801e-11f,1.15627324459942e-07f);
        p=MathF.FusedMultiplyAdd(p,xx,6.08574864600143e-05f);
        p=MathF.FusedMultiplyAdd(p,xx,8.51377133304701e-03f);
        p=MathF.FusedMultiplyAdd(p,xx,2.48287947061529e-01f);
        float q=MathF.FusedMultiplyAdd(xx,6.10247389755681e-13f,5.76102136993427e-09f);
        q=MathF.FusedMultiplyAdd(q,xx,6.29106785017040e-06f);
        q=MathF.FusedMultiplyAdd(q,xx,1.70198817374094e-03f);
        q=MathF.FusedMultiplyAdd(q,xx,1.16817656904453e-01f);
        q=MathF.FusedMultiplyAdd(q,xx,9.93151921023180e-01f);
        return MathF.Max(0f,(x*p)/q+0.5f);
    }
    internal static Span<float> GluInPlace(Span<float> data,int rows,int c)
    {
        if(rows<1||rows>1496||(c!=192&&c!=256&&c!=384&&c!=512)||data.Length!=checked(2*rows*c))throw new ArgumentException("Reference GLU shape.");
        foreach(float f in data)if(!float.IsFinite(f))throw new ArgumentException("Reference GLU finite.");
        for(int r=0;r<rows;r++)for(int k=0;k<c;k++)data[r*c+k]=data[2*r*c+k]*Logistic(data[(2*r+1)*c+k]);
        return data.Slice(0,rows*c);
    }
    internal static float Exp(float x)
    {
        x=MathF.Min(88.7762626647950f,MathF.Max(-103.9720840454f,x));
        float biased=MathF.FusedMultiplyAdd(x,1.44269504088896341f,12582912f);
        float m=biased-12582912f;
        x=MathF.FusedMultiplyAdd(m,-6.93145752e-1f,x);
        x=MathF.FusedMultiplyAdd(m,-1.42860677e-6f,x);
        float p=MathF.FusedMultiplyAdd(F(0x3ab4a000),x,F(0x3c092f6e));
        p=MathF.FusedMultiplyAdd(p,x,F(0x3d2aadad));p=MathF.FusedMultiplyAdd(p,x,F(0x3e2aaa28));
        p=MathF.FusedMultiplyAdd(p,x,F(0x3efffffb));p=MathF.FusedMultiplyAdd(p,x,1f);
        int raw=unchecked(BitConverter.SingleToInt32Bits(biased)<<23);
        int normal=Math.Clamp(raw,unchecked((int)0xc1000000),0x3f800000);
        float overflow=F(unchecked(raw-normal+0x3f800000));
        float scale=F(unchecked(normal+0x3f800000));
        p=MathF.FusedMultiplyAdd(p,x*overflow,overflow);
        return p*scale;
    }
    internal static float Log(float input)
    {
        if(float.IsPositiveInfinity(input))return input;
        if(!float.IsFinite(input)||input<1f)throw new ArgumentException("Reference positive log domain.");
        int bits=BitConverter.SingleToInt32Bits(input);
        float e=(bits>>23)-126;
        float x=F((bits&0x007fffff)|0x3f000000);
        bool small=x<0.707106781186547524f;
        float tmp=small?x:0f;
        x=x-1f;e=e-(small?1f:0f);x=x+tmp;
        float p=0.18256296349849254f*x+1.0000000190281063f;
        p=p*x+1.0000000190281136f;p=x*p;
        float q=0.049616247954120038f*x+0.59923249590823520f;
        q=q*x+1.4999999999999927f;q=q*x+1f;
        return e*0.69314718055994530942f+p/q;
    }
    internal static float Swoosh(float d)
    {
        float z=d-1f;
        float l=Log(Exp(z)+1f);
        return ((float.IsPositiveInfinity(l)?z:l)-d*0.08f)-0.3132616877555847f;
    }
    internal static void SwooshInPlace(Span<float> data,int rows,int c)
    {
        if(rows<1||rows>1496||(c!=192&&c!=256&&c!=384&&c!=512)||data.Length!=checked(rows*c))throw new ArgumentException("Reference Swoosh shape.");
        foreach(float v in data)if(!float.IsFinite(v))throw new ArgumentException("Reference Swoosh finite.");
        for(int i=0;i<data.Length;i++)data[i]=Swoosh(data[i]);
    }
}

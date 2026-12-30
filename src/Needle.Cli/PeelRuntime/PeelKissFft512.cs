using System;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed class PeelKissFft512
{
    internal const int N=512, Half=256, Spectrum=257, DiagnosticElements=4*N;
    internal const int CoefficientsBytes=(256*2+128*2)*4;
    private readonly float[] tw,super;
    private PeelKissFft512(float[] tw,float[] super){this.tw=tw;this.super=super;}
    private const string TwiddleSha="cb902fe99f60a6b0f3bccca802cc38a22cef1df95b9a17601844f226f6110de5";
    private const string SuperSha="2c57d3674150735f8f93552f40b7666893ff40a5d6a3be9f442455aae9174a6d";
    internal static PeelKissFft512 CreateExact()
    {
        if(!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("Exact KISS FFT coefficient compatibility requires little-endian FP32.");
        const double unit=1.0/256.0;
        const double step=unit*(-2.0*Math.PI);
        var twiddle=new float[512];
        for(int k=0;k<256;k++)
        {
            double phase=k*step;
            twiddle[2*k]=(float)Math.Cos(phase);
            twiddle[2*k+1]=(float)Math.Sin(phase);
        }
        var super=new float[256];
        for(int k=0;k<128;k++)
        {
            double phase=((k+1)*unit+0.5)*(-Math.PI);
            super[2*k]=(float)Math.Cos(phase);
            super[2*k+1]=(float)Math.Sin(phase);
        }
        Verify(twiddle,TwiddleSha);
        Verify(super,SuperSha);
        return new PeelKissFft512(twiddle,super);
    }
    private static void Verify(float[] values,string expected)
    {
        foreach(float f in values)if(!float.IsFinite(f))
            throw new InvalidOperationException("Nonfinite generated coefficient.");
        string actual=Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values.AsSpan()))).ToLowerInvariant();
        if(!actual.Equals(expected,StringComparison.Ordinal))
            throw new PlatformNotSupportedException("Exact KISS FFT generated coefficient identity mismatch: "+actual);
    }
    internal sealed class Session
    {
        internal const int ScratchPayloadBytes=N*4;
        readonly PeelKissFft512 plan;
        readonly float[] work=new float[N];
        internal Session(PeelKissFft512 model)=>plan=model??throw new ArgumentNullException(nameof(model));
        static int Rev4(int j)
        {
            int k=0;for(int i=0;i<4;i++){k=k*4+(j&3);j>>=2;}return k;
        }
        internal void Forward(ReadOnlySpan<float> x,Span<float> real,Span<float> imag,Span<float> diagnostic=default)
        {
            if(x.Length!=N||real.Length!=Spectrum||imag.Length!=Spectrum||(!diagnostic.IsEmpty&&diagnostic.Length!=DiagnosticElements)||
                x.Overlaps(real)||x.Overlaps(imag)||x.Overlaps(diagnostic)||real.Overlaps(imag)||real.Overlaps(diagnostic)||imag.Overlaps(diagnostic))
                throw new ArgumentException("Exact KISS FFT shape/ownership.");
            foreach(float f in x)if(!float.IsFinite(f))throw new ArgumentException("Finite prepared FFT input required.");
            for(int k=0;k<Half;k++){int q=Rev4(k)*2;work[2*k]=x[q];work[2*k+1]=x[q+1];}
            int stage=0;
            for(int m=1;m<=64;m*=4)
            {
                int stride=Half/(4*m);
                for(int g=0;g<Half;g+=4*m)for(int k=0;k<m;k++)
                {
                    int a=2*(g+k),b=a+2*m,c=b+2*m,d=c+2*m,j=2*k*stride;
                    float ar=work[a],ai=work[a+1],br=work[b],bi=work[b+1],cr=work[c],ci=work[c+1],dr=work[d],di=work[d+1];
                    float w1r=plan.tw[j],w1i=plan.tw[j+1],w2r=plan.tw[2*j],w2i=plan.tw[2*j+1],w3r=plan.tw[3*j],w3i=plan.tw[3*j+1];
                    float rp=br*w1r,rm=bi*w1i;float brr=rp-rm,bii=(bi*w1r)+(br*w1i);
                    float cp=cr*w2r,cm=ci*w2i,cii=(cr*w2i)+(ci*w2r);
                    float dp=dr*w3r,dm=di*w3i,dii=(dr*w3i)+(di*w3r);
                    float vr=(ar+cp)-cm,ur=(ar+cm)-cp,vi=ai+cii,ui=ai-cii;
                    float sr=(brr-dm)+dp,tr=(brr-dp)+dm,si=bii+dii;
                    work[a]=vr+sr;work[a+1]=vi+si;
                    work[c]=vr-sr;work[c+1]=vi-si;
                    work[b]=(ur+bii)-dii;work[b+1]=ui-tr;
                    work[d]=(ur+dii)-bii;work[d+1]=ui+tr;
                }
                if(!diagnostic.IsEmpty)work.AsSpan().CopyTo(diagnostic.Slice(stage*N,N));
                stage++;
            }
            real[0]=work[0]+work[1];imag[0]=0f;real[Half]=work[0]-work[1];imag[Half]=0f;
            for(int k=1;k<=128;k++)
            {
                int j=Half-k;
                float ar=work[2*j]+work[2*k],br=work[2*k]-work[2*j],bi=work[2*j+1]+work[2*k+1];
                float wr=plan.super[2*(k-1)],wi=plan.super[2*(k-1)+1];
                float rr=br*wr,ii=bi*wi,pi=(wr*bi)+(br*wi);
                real[k]=0.5f*((ar+rr)-ii);imag[k]=0.5f*((work[2*k+1]-work[2*j+1])+pi);
                real[j]=0.5f*((ar+ii)-rr);imag[j]=0.5f*((work[2*j+1]-work[2*k+1])+pi);
            }
        }
    }
}

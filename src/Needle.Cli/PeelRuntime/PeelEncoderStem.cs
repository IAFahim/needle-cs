using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelStemConvMath { Portable, OrtCpu1232X64Node1, OrtCpu1232X64Node1Activation, OrtCpu1232X64Node14, OrtCpu1232X64Node14Activation, OrtCpu1232X64Node27, OrtCpu1232X64Node27Activation }

internal sealed class PeelEncoderStem
{
    internal const int InputWidth = 80, C0 = 8, F0 = 80, C1 = 32, F1 = 39, C2 = 128, F2 = 19;
    internal const int MinFrames = 9, MaxFrames = 3000;
    private readonly float[] w0,b0,w1,b1,w2,b2;
    internal const int ModelTensorBytes = (C0*9+C0+C1*C0*9+C1+C2*C1*9+C2)*sizeof(float);

    private PeelEncoderStem(float[] w0,float[] b0,float[] w1,float[] b1,float[] w2,float[] b2)
    {
        this.w0=w0; this.b0=b0; this.w1=w1; this.b1=b1; this.w2=w2; this.b2=b2;
    }

    internal static PeelEncoderStem LoadPinned(PeelPinnedModelTensors table)
    {
        return new PeelEncoderStem(
            PeelInitialTensorData.Floats(table,"a.conv.0.weight","ded431a6c2a1958c87236c015982936199600860bc6ca73f27bcddcddf7bd5be",8,1,3,3),
            PeelInitialTensorData.Floats(table,"a.conv.0.bias","91d72fdd6c81d782bdcfe488041507a0fbbca7537740d72a8e7c7f96c16f8c71",8),
            PeelInitialTensorData.Floats(table,"a.conv.4.weight","6e2d74df79170715e0d8f2becef4200aab59369a9462b6d039c8702eb35bb33d",32,8,3,3),
            PeelInitialTensorData.Floats(table,"a.conv.4.bias","d0b5244b7784263a016721f91399332093130b4e02d6acf2a53d21688e8146dc",32),
            PeelInitialTensorData.Floats(table,"a.conv.7.weight","ecc58a102a0ef7c7f900c30b8a20d69f33d3853452b42c13e5316fd9bb281d34",128,32,3,3),
            PeelInitialTensorData.Floats(table,"a.conv.7.bias","818000a3a69234af1b6c0912049f872277b3a6106272212d58a87923833ad46f",128));
    }

    internal static PeelEncoderStem Load(string directory)
    {
        return new PeelEncoderStem(
            ReadFloats(directory,"stem-w0.f32",C0*9,"ded431a6c2a1958c87236c015982936199600860bc6ca73f27bcddcddf7bd5be"),
            ReadFloats(directory,"stem-b0.f32",C0,"91d72fdd6c81d782bdcfe488041507a0fbbca7537740d72a8e7c7f96c16f8c71"),
            ReadFloats(directory,"stem-w1.f32",C1*C0*9,"6e2d74df79170715e0d8f2becef4200aab59369a9462b6d039c8702eb35bb33d"),
            ReadFloats(directory,"stem-b1.f32",C1,"d0b5244b7784263a016721f91399332093130b4e02d6acf2a53d21688e8146dc"),
            ReadFloats(directory,"stem-w2.f32",C2*C1*9,"ecc58a102a0ef7c7f900c30b8a20d69f33d3853452b42c13e5316fd9bb281d34"),
            ReadFloats(directory,"stem-b2.f32",C2,"818000a3a69234af1b6c0912049f872277b3a6106272212d58a87923833ad46f"));
    }

    private static float[] ReadFloats(string directory,string file,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,file));
        if(raw.Length!=count*sizeof(float)||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned stem tensor identity: "+file);
        var x=new float[count];
        for(int i=0;i<count;++i)
        {
            x[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
            if(!float.IsFinite(x[i]))throw new InvalidDataException("Nonfinite stem tensor.");
        }
        return x;
    }

    internal static (int H0,int H1,int H2) Shapes(int frames)
    {
        if(frames<MinFrames||frames>MaxFrames)
            throw new ArgumentOutOfRangeException(nameof(frames));
        int h0=frames-2,h1=(h0-3)/2+1,h2=h1-2;
        return(h0,h1,h2);
    }

    private static float Activate(float value)
    {
        float z=value-1f;
        float sp=MathF.Max(0f,z)+MathF.Log(1f+MathF.Exp(-MathF.Abs(z)));
        return (sp-value*0.08f)-0.3132616877555847f;
    }

    private static float ActivateReference(float value)
    {
        float z=value-1f;
        float exp=PeelMlasReferenceConv.Exp(-MathF.Abs(0f-z));
        float sp=MathF.Max(0f,z)+PeelMlasReferenceConv.Log(1f+exp);
        return (sp-value*0.08f)-0.3132616877555847f;
    }

    internal sealed class Session
    {
        internal const int ScratchPayloadBytes=(3*C0*F0+3*C1*F1)*sizeof(float);
        private readonly PeelEncoderStem model;
        private readonly PeelStemConvMath math;
        private readonly float[] cache0=new float[3*C0*F0];
        private readonly float[] cache1=new float[3*C1*F1];

        internal Session(PeelEncoderStem model,PeelStemConvMath math=PeelStemConvMath.Portable)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));
            if(math!=PeelStemConvMath.Portable&&math!=PeelStemConvMath.OrtCpu1232X64Node1&&math!=PeelStemConvMath.OrtCpu1232X64Node1Activation&&math!=PeelStemConvMath.OrtCpu1232X64Node14&&math!=PeelStemConvMath.OrtCpu1232X64Node14Activation&&math!=PeelStemConvMath.OrtCpu1232X64Node27&&math!=PeelStemConvMath.OrtCpu1232X64Node27Activation)
                throw new ArgumentOutOfRangeException(nameof(math));
            this.math=math;
        }

        internal int Run(ReadOnlySpan<float> x,Span<float> y,int frames)
        {
            var shape=Validate(x,y,frames);
            RunCore(x,y,shape.H0,shape.H1,shape.H2,default,default,default,default,default);
            return shape.H2;
        }

        internal int RunDiagnostic(ReadOnlySpan<float> x,Span<float> y,int frames,
            Span<float> raw0,Span<float> act0,Span<float> raw1,Span<float> act1,Span<float> raw2)
        {
            var q=Validate(x,y,frames);
            if(raw0.Length!=C0*q.H0*F0||act0.Length!=raw0.Length||
                raw1.Length!=C1*q.H1*F1||act1.Length!=raw1.Length||
                raw2.Length!=C2*q.H2*F2)
                throw new ArgumentException("Incorrect stem diagnostic matrix shape.");
            if(x.Overlaps(raw0)||x.Overlaps(act0)||x.Overlaps(raw1)||x.Overlaps(act1)||x.Overlaps(raw2)||
                y.Overlaps(raw0)||y.Overlaps(act0)||y.Overlaps(raw1)||y.Overlaps(act1)||y.Overlaps(raw2)||
                raw0.Overlaps(act0)||raw0.Overlaps(raw1)||raw0.Overlaps(act1)||raw0.Overlaps(raw2)||
                act0.Overlaps(raw1)||act0.Overlaps(act1)||act0.Overlaps(raw2)||
                raw1.Overlaps(act1)||raw1.Overlaps(raw2)||act1.Overlaps(raw2))
                throw new ArgumentException("Aliased stem diagnostics.");
            RunCore(x,y,q.H0,q.H1,q.H2,raw0,act0,raw1,act1,raw2);
            return q.H2;
        }

        private static (int H0,int H1,int H2) Validate(ReadOnlySpan<float> x,Span<float> y,int frames)
        {
            var q=Shapes(frames);
            if(x.Length!=frames*InputWidth||y.Length!=C2*q.H2*F2||x.Overlaps(y))
                throw new ArgumentException("Invalid stem shape or aliased input/output.");
            foreach(float v in x)
                if(!float.IsFinite(v)||v < -64f||v > 64f)
                    throw new ArgumentException("Stem features must be finite and bounded.",nameof(x));
            return q;
        }

        private void RunCore(ReadOnlySpan<float> x,Span<float> y,int h0,int h1,int h2,
            Span<float> raw0,Span<float> act0,Span<float> raw1,Span<float> act1,Span<float> raw2)
        {
            int needed0=raw0.IsEmpty?2*(h1-1)+3:h0;
            for(int t0=0;t0<needed0;++t0)
            {
                Produce0(x,t0,h0,raw0,act0);
                if(t0<2||(t0&1)!=0)continue;
                int t1=(t0-2)/2;
                Produce1(t0,t1,h1,raw1,act1);
                if(t1>=2)Produce2(t1,h2,y,raw2);
            }
        }

        private void Produce0(ReadOnlySpan<float> x,int row,int height,Span<float> raw,Span<float> activated)
        {
            int slot=(row%3)*C0*F0;
            for(int j=0;j<C0;++j)
            {
                int wb=j*9,cb=slot+j*F0;
                for(int f=0;f<F0;++f)
                {
                    float sum=0f;
                    for(int ky=0;ky<3;++ky)
                    {
                        int ib=(row+ky)*InputWidth+f-1;
                        int wk=wb+ky*3;
                        if(math!=PeelStemConvMath.Portable)
                        {
                            if(f>0)sum=MathF.FusedMultiplyAdd(x[ib],model.w0[wk],sum);
                            sum=MathF.FusedMultiplyAdd(x[ib+1],model.w0[wk+1],sum);
                            if(f+1<F0)sum=MathF.FusedMultiplyAdd(x[ib+2],model.w0[wk+2],sum);
                        }
                        else
                        {
                            if(f>0)sum+=x[ib]*model.w0[wk];
                            sum+=x[ib+1]*model.w0[wk+1];
                            if(f+1<F0)sum+=x[ib+2]*model.w0[wk+2];
                        }
                    }
                    float v=sum+model.b0[j],a=(math==PeelStemConvMath.OrtCpu1232X64Node1Activation||math==PeelStemConvMath.OrtCpu1232X64Node14||math==PeelStemConvMath.OrtCpu1232X64Node14Activation||math==PeelStemConvMath.OrtCpu1232X64Node27||math==PeelStemConvMath.OrtCpu1232X64Node27Activation)?ActivateReference(v):Activate(v);
                    cache0[cb+f]=a;
                    if(!raw.IsEmpty)
                    {
                        int at=(j*height+row)*F0+f;
                        raw[at]=v; activated[at]=a;
                    }
                }
            }
        }

        private static float Dot3(float[] cache,float[] kernel,int wb,int channels,int width,int oldest,int f)
        {
            int s0=(oldest%3)*channels*width+f;
            int s1=((oldest+1)%3)*channels*width+f;
            int s2=((oldest+2)%3)*channels*width+f;
            float sum=0f;
            for(int c=0;c<channels;++c)
            {
                int w=wb+c*9,cb=c*width;
                int a=s0+cb;
                sum+=cache[a]*kernel[w];sum+=cache[a+1]*kernel[w+1];sum+=cache[a+2]*kernel[w+2];
                int b=s1+cb;
                sum+=cache[b]*kernel[w+3];sum+=cache[b+1]*kernel[w+4];sum+=cache[b+2]*kernel[w+5];
                int d=s2+cb;
                sum+=cache[d]*kernel[w+6];sum+=cache[d+1]*kernel[w+7];sum+=cache[d+2]*kernel[w+8];
            }
            return sum;
        }

        private static float Dot3FirstBlockReference(float[] cache,float[] kernel,int wb,int oldest,int f)
        {
            float sum=0f;
            for(int ky=0;ky<3;++ky)
            {
                int ib=((oldest+ky)%3)*C0*F0+f;
                for(int kx=0;kx<3;++kx)
                    for(int c=0;c<C0;++c)
                        sum=MathF.FusedMultiplyAdd(cache[ib+c*F0+kx],kernel[wb+c*9+ky*3+kx],sum);
            }
            return sum;
        }

        private void Produce1(int newest0,int row,int height,Span<float> raw,Span<float> activated)
        {
            int slot=(row%3)*C1*F1;
            for(int j=0;j<C1;++j)
            {
                int wb=j*C0*9,cb=slot+j*F1;
                for(int f=0;f<F1;++f)
                {
                    float sum=(math==PeelStemConvMath.OrtCpu1232X64Node14||math==PeelStemConvMath.OrtCpu1232X64Node14Activation||math==PeelStemConvMath.OrtCpu1232X64Node27||math==PeelStemConvMath.OrtCpu1232X64Node27Activation)?
                        Dot3FirstBlockReference(cache0,model.w1,wb,newest0-2,f*2):
                        Dot3(cache0,model.w1,wb,C0,F0,newest0-2,f*2);
                    float v=sum+model.b1[j];
                    float a=(math==PeelStemConvMath.OrtCpu1232X64Node14Activation||math==PeelStemConvMath.OrtCpu1232X64Node27||math==PeelStemConvMath.OrtCpu1232X64Node27Activation)?ActivateReference(v):Activate(v);
                    cache1[cb+f]=a;
                    if(!raw.IsEmpty)
                    {
                        int at=(j*height+row)*F1+f;
                        raw[at]=v;activated[at]=a;
                    }
                }
            }
        }

        private static float Dot3FourBlocksReference(float[] cache,float[] kernel,int wb,int oldest,int f)
        {
            float total=0f;
            for(int block=0;block<C1;block+=8)
            {
                float partial=0f;
                for(int ky=0;ky<3;++ky)
                {
                    int ib=((oldest+ky)%3)*C1*F1+f;
                    for(int kx=0;kx<3;++kx)
                        for(int c=block;c<block+8;++c)
                            partial=MathF.FusedMultiplyAdd(cache[ib+c*F1+kx],kernel[wb+c*9+ky*3+kx],partial);
                }
                total=block==0?partial:partial+total;
            }
            return total;
        }

        private void Produce2(int newest1,int height,Span<float> y,Span<float> raw)
        {
            int row=newest1-2;
            for(int j=0;j<C2;++j)
            {
                int wb=j*C1*9,ob=(j*height+row)*F2;
                for(int f=0;f<F2;++f)
                {
                    float sum=(math==PeelStemConvMath.OrtCpu1232X64Node27||math==PeelStemConvMath.OrtCpu1232X64Node27Activation)?
                        Dot3FourBlocksReference(cache1,model.w2,wb,row,f*2):
                        Dot3(cache1,model.w2,wb,C1,F1,row,f*2);
                    float v=sum+model.b2[j];
                    if(!raw.IsEmpty)raw[ob+f]=v;
                    y[ob+f]=math==PeelStemConvMath.OrtCpu1232X64Node27Activation?ActivateReference(v):Activate(v);
                }
            }
        }
    }
}

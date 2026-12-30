using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelConvNextMath { Portable, OrtCpu1232X64 }

internal sealed class PeelConvNext
{
    internal const int Channels=128, Hidden=384, Width=19, MinRows=1, MaxRows=1496;
    internal const int TensorBytes=(Channels*49+Channels+Hidden*Channels+Hidden+Channels*Hidden+Channels)*sizeof(float);
    private readonly float[] dw,db,w1,b1,w2,b2;

    private PeelConvNext(float[] dw,float[] db,float[] w1,float[] b1,float[] w2,float[] b2)
    {
        this.dw=dw;this.db=db;this.w1=w1;this.b1=b1;this.w2=w2;this.b2=b2;
    }

    internal static PeelConvNext LoadPinned(PeelPinnedModelTensors table)
    {
        return new PeelConvNext(
            PeelInitialTensorData.Floats(table,"a.convnext.depthwise_conv.weight","8960606737a7ba0ef40e4ae12aee05d2a77939d003d485e6568fedec49cbf7d1",128,1,7,7),
            PeelInitialTensorData.Floats(table,"a.convnext.depthwise_conv.bias","10382ad622cbfcfdda6d0e2d776d975c5213873391a0fb74d1fb7bbe9044cfc4",128),
            PeelInitialTensorData.Floats(table,"a.convnext.pointwise_conv1.weight","b8f8c9314ae8a02ae879e592ee16a4fcf329a6dc18e06d8f98fbd83663af9be2",384,128,1,1),
            PeelInitialTensorData.Floats(table,"a.convnext.pointwise_conv1.bias","48142a86ea8d9d363bcb1e6419bc3ab58b8f98bc55be16c8366df824afd83d5d",384),
            PeelInitialTensorData.Floats(table,"a.convnext.pointwise_conv2.weight","c7dcc861a57f4c32ff7733f59b7f291f1b3dda81822373ed75f457cdff8f8527",128,384,1,1),
            PeelInitialTensorData.Floats(table,"a.convnext.pointwise_conv2.bias","087090f86b99728f527f3c46f06dda9d2f149e06298c9d90a8a048a2d04835f7",128));
    }

    internal static PeelConvNext Load(string directory)
    {
        return new PeelConvNext(
            Read(directory,"convnext-dw.f32",Channels*49,"8960606737a7ba0ef40e4ae12aee05d2a77939d003d485e6568fedec49cbf7d1"),
            Read(directory,"convnext-db.f32",Channels,"10382ad622cbfcfdda6d0e2d776d975c5213873391a0fb74d1fb7bbe9044cfc4"),
            Read(directory,"convnext-w1.f32",Hidden*Channels,"b8f8c9314ae8a02ae879e592ee16a4fcf329a6dc18e06d8f98fbd83663af9be2"),
            Read(directory,"convnext-b1.f32",Hidden,"48142a86ea8d9d363bcb1e6419bc3ab58b8f98bc55be16c8366df824afd83d5d"),
            Read(directory,"convnext-w2.f32",Channels*Hidden,"c7dcc861a57f4c32ff7733f59b7f291f1b3dda81822373ed75f457cdff8f8527"),
            Read(directory,"convnext-b2.f32",Channels,"087090f86b99728f527f3c46f06dda9d2f149e06298c9d90a8a048a2d04835f7"));
    }

    private static float[] Read(string directory,string file,int count,string sha)
    {
        byte[] bytes=File.ReadAllBytes(Path.Combine(directory,file));
        if(bytes.Length!=count*sizeof(float)||!Convert.ToHexString(SHA256.HashData(bytes)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned ConvNext tensor identity: "+file);
        var result=new float[count];
        for(int i=0;i<count;++i)
        {
            result[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i*4,4)));
            if(!float.IsFinite(result[i]))throw new InvalidDataException("Nonfinite ConvNext tensor.");
        }
        return result;
    }

    private static float Activate(float x)
    {
        float q=x-4f;
        float sp=MathF.Max(0f,q)+MathF.Log(1f+MathF.Exp(-MathF.Abs(q)));
        return (sp-x*0.08f)-0.035f;
    }

    private static float ActivateReference(float x)
    {
        float q=x-4f;
        float exp=PeelMlasReferenceConv.Exp(-MathF.Abs(0f-q));
        float sp=MathF.Max(0f,q)+PeelMlasReferenceConv.Log(1f+exp);
        return (sp-x*0.08f)-0.035f;
    }

    private static float PointwiseReference(float[] input,float[] weights,int wb,int channels)
    {
        float total=0f;
        for(int batch=0;batch<channels;batch+=128)
        {
            float partial=0f;
            int end=Math.Min(channels,batch+128);
            for(int c=batch;c<end;++c)
                partial=MathF.FusedMultiplyAdd(input[c],weights[wb+c],partial);
            total=batch==0?partial:partial+total;
        }
        return total;
    }

    internal static int FeatureCount(int rows)
    {
        if(rows<MinRows||rows>MaxRows)throw new ArgumentOutOfRangeException(nameof(rows));
        return Channels*rows*Width;
    }

    internal sealed class Session
    {
        internal const int ScratchPayloadBytes=(Channels+Hidden)*sizeof(float);
        private readonly PeelConvNext model;
        private readonly PeelConvNextMath math;
        private readonly float[] depth=new float[Channels];
        private readonly float[] activated=new float[Hidden];

        internal Session(PeelConvNext model,PeelConvNextMath math=PeelConvNextMath.Portable)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));
            if(math!=PeelConvNextMath.Portable&&math!=PeelConvNextMath.OrtCpu1232X64)
                throw new ArgumentOutOfRangeException(nameof(math));
            this.math=math;
        }

        internal int Run(ReadOnlySpan<float> x,Span<float> y,int rows)
        {
            Validate(x,y,rows);
            RunCore(x,y,rows,default,default,default,default);
            return rows;
        }

        internal int RunDiagnostic(ReadOnlySpan<float> x,Span<float> y,int rows,
            Span<float> depthwise,Span<float> raw1,Span<float> act1,Span<float> raw2)
        {
            Validate(x,y,rows);
            if(depthwise.Length!=x.Length||raw2.Length!=x.Length||raw1.Length!=Hidden*rows*Width||act1.Length!=raw1.Length)
                throw new ArgumentException("Incorrect ConvNext diagnostic shape.");
            if(x.Overlaps(depthwise)||x.Overlaps(raw1)||x.Overlaps(act1)||x.Overlaps(raw2)||
                y.Overlaps(depthwise)||y.Overlaps(raw1)||y.Overlaps(act1)||y.Overlaps(raw2)||
                depthwise.Overlaps(raw1)||depthwise.Overlaps(act1)||depthwise.Overlaps(raw2)||
                raw1.Overlaps(act1)||raw1.Overlaps(raw2)||act1.Overlaps(raw2))
                throw new ArgumentException("Aliased ConvNext diagnostics.");
            RunCore(x,y,rows,depthwise,raw1,act1,raw2);
            return rows;
        }

        private static void Validate(ReadOnlySpan<float> x,Span<float> y,int rows)
        {
            int count=FeatureCount(rows);
            if(x.Length!=count||y.Length!=count||x.Overlaps(y))
                throw new ArgumentException("Invalid ConvNext shape or aliased input/output.");
            foreach(float value in x)
                if(!float.IsFinite(value)||value < -32768f||value > 32768f)
                    throw new ArgumentException("ConvNext features must be finite and bounded.",nameof(x));
        }

        private void RunCore(ReadOnlySpan<float> x,Span<float> y,int rows,
            Span<float> depthwise,Span<float> raw1,Span<float> act1,Span<float> raw2)
        {
            int plane=rows*Width;
            bool reference=math==PeelConvNextMath.OrtCpu1232X64;
            for(int r=0;r<rows;++r)
            {
                int kyFirst=Math.Max(0,3-r),kyEnd=Math.Min(7,rows+3-r);
                for(int f=0;f<Width;++f)
                {
                    int pos=r*Width+f,kxFirst=Math.Max(0,3-f),kxEnd=Math.Min(7,Width+3-f);
                    for(int c=0;c<Channels;++c)
                    {
                        float sum=0f;
                        int wb=c*49,xb=c*plane;
                        for(int ky=kyFirst;ky<kyEnd;++ky)
                        {
                            int wx=wb+ky*7,ix=xb+(r+ky-3)*Width+f-3;
                            if(reference)
                            {
                                for(int kx=kxFirst;kx<kxEnd;++kx)
                                    sum=MathF.FusedMultiplyAdd(x[ix+kx],model.dw[wx+kx],sum);
                            }
                            else
                            {
                                for(int kx=kxFirst;kx<kxEnd;++kx)
                                    sum+=x[ix+kx]*model.dw[wx+kx];
                            }
                        }
                        float z=sum+model.db[c];
                        depth[c]=z;
                        if(!depthwise.IsEmpty)depthwise[xb+pos]=z;
                    }

                    for(int j=0;j<Hidden;++j)
                    {
                        int wb=j*Channels;
                        float sum=0f;
                        if(reference)sum=PointwiseReference(depth,model.w1,wb,Channels);
                        else for(int c=0;c<Channels;++c)sum+=depth[c]*model.w1[wb+c];
                        float z=sum+model.b1[j],a=reference?ActivateReference(z):Activate(z);
                        activated[j]=a;
                        if(!raw1.IsEmpty)
                        {
                            int at=j*plane+pos;
                            raw1[at]=z;act1[at]=a;
                        }
                    }
                    for(int j=0;j<Channels;++j)
                    {
                        int wb=j*Hidden,at=j*plane+pos;
                        float sum=0f;
                        if(reference)sum=PointwiseReference(activated,model.w2,wb,Hidden);
                        else for(int c=0;c<Hidden;++c)sum+=activated[c]*model.w2[wb+c];
                        float z=sum+model.b2[j];
                        if(!raw2.IsEmpty)raw2[at]=z;
                        y[at]=x[at]+z;
                    }
                }
            }
        }
    }
}

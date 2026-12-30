using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal enum PeelTransitionReduction { SequentialGraph, OrtCpu1232 }

internal sealed partial class PeelEncoderTransition
{
    internal const int MaxFullFrames=3000;
    internal const int ScratchPayloadBytes=8*sizeof(int);
    internal int Stage { get; }
    internal int Width { get; }
    internal int PreviousWidth { get; }
    internal int Factor { get; }
    internal int ParameterPayloadBytes => (weights.Length+bypass.Length)*4;
    private readonly float[] weights,bypass;
    private PeelEncoderTransition(int stage,int width,int previousWidth,int factor,float[] w,float[] s)
    {
        Stage=stage;Width=width;PreviousWidth=previousWidth;Factor=factor;
        weights=w;bypass=s;
    }
    internal static PeelEncoderTransition Load(string directory,int stage)
    {
        (int c,int previous,int f,string wh,string? bh)=stage switch {
            1 => (256, 192, 2, "251471d4053f8d4445b5434aed9bfbb7f12fe73394150b6765e398cb7c2c1538", "823897c4d61a86a25603636fbb9cdfc628da081bbe60ec640c6baa0406f32318"),
            2 => (384, 256, 4, "821f98c1539404c3b638d27511c59851042c49b4c45d0b14076a11010b36c3d3", "cc7c84f6ded50faa5acbbd702fadb103850021718af8cf039b3341c4cc298da8"),
            3 => (512, 384, 8, "2eab2ada42b2dc6f0340c9d64676f64d48e428387591b005a3e9e0534e6ad1f8", "a3cd75a1f6242c0ddb73d7e993a837d794e1d5e9242987c4c511fe4aef74dc66"),
            4 => (384, 512, 4, "7091561d6854ea85fd19463a8feed0547a88e5c2dd32606799f120d121bc6502", "f000767ed959c65af9103601f3a4cf5524dc9f2d24ff57312222a74993519f07"),
            5 => (256, 384, 2, "3c4953633fc825823d7763f02740d69b277b76f006bd597fc25fa8f348a0d026", "764075aad8ac24b0846ac8b4f4f394a78f9ea1d58b4bc37febc1d6d7b161e431"),
            6 => (512, 512, 2, "f4c1fec577eaf68e3c1f3e8abb656ea7134abe9d8a1177f1055e7fb44fce9a36", null),
            _ => throw new ArgumentOutOfRangeException(nameof(stage))
        };
        var w=Read(directory,"s"+stage+".weights.f32",f,wh);
        var scale=bh==null?Array.Empty<float>():Read(directory,"s"+stage+".bypass.f32",c,bh);
        return new PeelEncoderTransition(stage,c,previous,f,w,scale);
    }
    private static float[] Read(string dir,string name,int n,string hash)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(dir,name));
        if (raw.Length!=checked(n*4)||!Convert.ToHexString(SHA256.HashData(raw)).Equals(hash,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Transition parameter identity mismatch: "+name);
        var a=new float[n];
        for(int i=0;i<n;++i) {
            a[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
            if(!float.IsFinite(a[i]))throw new InvalidDataException("Nonfinite transition parameter.");
        }
        return a;
    }
    private static int Rows(int frames,int batch)
    {
        if(frames<1||frames>MaxFullFrames||batch<1)throw new ArgumentOutOfRangeException("Invalid transition frames or batch.");
        return checked(frames*batch);
    }
    private static void ExactLength(ReadOnlySpan<float> a,int n)
    {
        if(a.Length!=n)throw new ArgumentException("Incorrect transition tensor length.");
    }
    private static bool AliasAtStart(ReadOnlySpan<float> a,Span<float> b)
    {
        if(!a.Overlaps(b,out int offset))return false;
        if(offset!=0)throw new ArgumentException("Partially overlapping transition tensor.");
        return true;
    }
    internal static int DownFrames(int frames,int factor)
    {
        if(frames<0||frames>MaxFullFrames||(factor!=1&&factor!=2&&factor!=4&&factor!=8))
            throw new ArgumentOutOfRangeException("Invalid frames or factor.");
        return frames/factor+(frames%factor==0?0:1);
    }
    internal int DownFrames(int frames)=>DownFrames(frames,Factor);
    internal int FullElements(int frames,int batch)=>checked(Rows(frames,batch)*Width);
    internal int DownElements(int frames,int batch)
    {
        _=Rows(frames,batch);
        return checked(DownFrames(frames)*batch*Width);
    }
    internal void ChannelTransform(ReadOnlySpan<float> input,Span<float> output,int frames,int batch)
    {
        if(Stage==6)throw new InvalidOperationException("Final output downsample has no channel transform.");
        int rows=Rows(frames,batch);ExactLength(input,checked(rows*PreviousWidth));ExactLength(output,checked(rows*Width));
        bool inplace=AliasAtStart(input,output);
        int n=Math.Min(PreviousWidth,Width);
        for(int j=0;j<rows;++j) {
            int i=inplace&&Width>PreviousWidth?rows-1-j:j;
            var dst=output.Slice(i*Width,Width);
            input.Slice(i*PreviousWidth,n).CopyTo(dst);
            dst.Slice(n).Clear();
        }
    }

    internal void WeightedDownsample(ReadOnlySpan<float> input,Span<float> output,int frames,int batch,PeelTransitionReduction reduction)
    {
        ExactLength(input,FullElements(frames,batch));ExactLength(output,DownElements(frames,batch));
        _=AliasAtStart(input,output);
        if(reduction!=PeelTransitionReduction.SequentialGraph&&reduction!=PeelTransitionReduction.OrtCpu1232)
            throw new ArgumentOutOfRangeException(nameof(reduction));
        int G=DownFrames(frames),plane=checked(batch*Width);
        bool split=Factor==8&&G>=2&&reduction==PeelTransitionReduction.OrtCpu1232;
        Span<int> offsets=stackalloc int[8];
        int boundary=split?4:Factor;
        for(int g=0;g<G;++g) {
            int start=g*Factor;
            for(int k=0;k<Factor;++k)offsets[k]=Math.Min(start+k,frames-1)*plane;
            for(int j=0;j<plane;++j) {
                float a=0f,b=0f;
                for(int k=0;k<boundary;++k) {
                    float product=input[offsets[k]+j]*weights[k];
                    a=a+product;
                }
                if(split) {
                    for(int k=4;k<8;++k) {
                        float product=input[offsets[k]+j]*weights[k];
                        b=b+product;
                    }
                    a=a+b;
                }
                output[g*plane+j]=a==0f?0f:a;
            }
        }
    }
    internal void UpsampleCrop(ReadOnlySpan<float> coarse,Span<float> output,int frames,int batch)
    {
        if(Stage==6)throw new InvalidOperationException("Final output downsample has no upsample.");
        ExactLength(coarse,DownElements(frames,batch));ExactLength(output,FullElements(frames,batch));
        bool inplace=AliasAtStart(coarse,output);int plane=checked(batch*Width);
        for(int j=0;j<frames;++j) {
            int t=inplace?frames-1-j:j;
            coarse.Slice((t/Factor)*plane,plane).CopyTo(output.Slice(t*plane,plane));
        }
    }

    internal void CombineUpsampled(ReadOnlySpan<float> original,ReadOnlySpan<float> coarse,Span<float> output,int frames,int batch)
    {
        if(Stage==6)throw new InvalidOperationException("Final output downsample has no combiner.");
        int full=FullElements(frames,batch);
        ExactLength(original,full);ExactLength(coarse,DownElements(frames,batch));ExactLength(output,full);
        _=AliasAtStart(original,output);
        if(coarse.Overlaps(output))throw new ArgumentException("Combiner coarse tensor overlaps destination.");
        int plane=checked(batch*Width);
        for(int t=0;t<frames;++t) {
            int a=t*plane,d=(t/Factor)*plane;
            for(int b=0;b<batch;++b)
                for(int c=0;c<Width;++c) {
                    int j=b*Width+c;
                    float o=original[a+j];
                    float delta=coarse[d+j]-o;
                    float scaled=delta*bypass[c];
                    output[a+j]=o+scaled;
                }
        }
    }

    internal static int StemLength(long features)
    {
        if(features<7)throw new ArgumentOutOfRangeException(nameof(features));
        long v=(features-7)/2;
        if(v>MaxFullFrames)throw new ArgumentOutOfRangeException(nameof(features));
        return (int)v;
    }
    internal static void BuildMask(ReadOnlySpan<long> featureLengths,Span<bool> mask,int fullFrames,int factor)
    {
        int batch=featureLengths.Length;_=Rows(fullFrames,batch);
        int G=DownFrames(fullFrames,factor);
        if(mask.Length!=checked(batch*G))throw new ArgumentException("Incorrect mask length.");
        foreach(long n in featureLengths)if(StemLength(n)>fullFrames)throw new ArgumentOutOfRangeException(nameof(featureLengths));
        for(int b=0;b<batch;++b) {
            int valid=StemLength(featureLengths[b]);
            for(int g=0;g<G;++g)mask[b*G+g]=g*factor>=valid;
        }
    }
    internal static void SliceFullMask(ReadOnlySpan<bool> full,Span<bool> mask,int frames,int batch,int factor)
    {
        int rows=Rows(frames,batch),G=DownFrames(frames,factor);
        if(full.Length!=rows||mask.Length!=checked(batch*G))throw new ArgumentException("Incorrect mask length.");
        if(full.Overlaps(mask,out int offset)&&offset!=0)throw new ArgumentException("Partially overlapping mask.");
        for(int b=0;b<batch;++b)
            for(int g=0;g<G;++g)mask[b*G+g]=full[b*frames+g*factor];
    }
    internal static long FinalLength(long stemLength)
    {
        if(stemLength<0||stemLength>MaxFullFrames)throw new ArgumentOutOfRangeException(nameof(stemLength));
        return stemLength/2+stemLength%2;
    }
    internal static void FinalConcat(ReadOnlySpan<float> stage5,ReadOnlySpan<float> stage4,ReadOnlySpan<float> stage3,Span<float> output,int frames,int batch)
    {
        int rows=Rows(frames,batch);
        ExactLength(stage5,checked(rows*256));ExactLength(stage4,checked(rows*384));ExactLength(stage3,checked(rows*512));ExactLength(output,checked(rows*512));
        if(stage5.Overlaps(output)||stage4.Overlaps(output)||stage3.Overlaps(output))
            throw new ArgumentException("Final concat tensors overlap destination.");
        for(int i=0;i<rows;++i) {
            var dst=output.Slice(i*512,512);
            stage5.Slice(i*256,256).CopyTo(dst);
            stage4.Slice(i*384+256,128).CopyTo(dst.Slice(256));
            stage3.Slice(i*512+384,128).CopyTo(dst.Slice(384));
        }
    }
}

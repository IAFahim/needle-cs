using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;

namespace Needle.Experimental.Peel;

public readonly struct PeelToken
{
    public int TokenId { get; }
    public int LocalEncoderFrame { get; }
    internal PeelToken(int tokenId,int localEncoderFrame){TokenId=tokenId;LocalEncoderFrame=localEncoderFrame;}
}

public sealed class PeelRecognitionResult
{
    internal PeelRecognitionResult(int encoderFrames,PeelToken[] tokens){EncoderFrames=encoderFrames;Tokens=tokens;}
    public int EncoderFrames { get; }
    public ReadOnlyMemory<PeelToken> Tokens { get; }
}

internal interface IPeelRecognitionTrace
{
    void Encoder<T>(string field,T[] values) where T:unmanaged;
    void Decoder(int frame,ReadOnlySpan<long> context,ReadOnlySpan<float> encoder,
        PeelCachedDecoder.Session decoder,ReadOnlySpan<float> hidden,ReadOnlySpan<float> logits,int token,ReadOnlySpan<long> next);
}

public sealed class PeelRecognizer
{
    public const int SampleRate=16000;
    public const int MinimumSamples=1360;
    public const int MaximumSamples=480000;
    public const int VocabularySize=500;
    const int PC=128,PF=19,PW=PC*PF,C0=192;
    const PeelDotProfile Q=PeelDotProfile.LegacySaturatingPairs;
    const PeelFfMath MP=PeelFfMath.OrtCpu1232X64;
    static readonly int[] Width=[192,256,384,512,384,256];
    static readonly int[] Factors=[1,2,4,8,4,2];
    static readonly int[] Depth=[2,2,3,4,3,2];
    static readonly int[] Starts=[78,359,640,907,1210,1476,1729,2032,2298,2551,2804,3097,3360,3613,3906,4169];
    readonly PeelFbank.Session frontend;
    readonly Encoder encoder;
    readonly PeelCachedDecoder decoder;
    readonly PeelJoiner joiner;
    int busy;
    static void Check(bool value,string detail){if(!value)throw new InvalidOperationException(detail);}

    private PeelRecognizer(string directory,CancellationToken cancellationToken)
    {
        if(string.IsNullOrWhiteSpace(directory))throw new ArgumentException("Original local model directory required.",nameof(directory));
        if(!BitConverter.IsLittleEndian)throw new PlatformNotSupportedException("Little-endian original tensor byte layout required.");
        cancellationToken.ThrowIfCancellationRequested();
        frontend=new PeelFbank.Session(new PeelFbank(PeelKissFft512.CreateExact()));
        encoder=new Encoder(directory,cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        var decoderTable=PeelPinnedModelTensors.Open(PeelPinnedGraph.Decoder,directory,cancellationToken);
        Check(decoderTable.Count==9,"Authenticated original decoder initializer count");
        decoder=PeelCachedDecoder.LoadPinned(decoderTable);
        cancellationToken.ThrowIfCancellationRequested();
        var joinerTable=PeelPinnedModelTensors.Open(PeelPinnedGraph.Joiner,directory,cancellationToken);
        Check(joinerTable.Count==4,"Authenticated original joiner initializer count");
        joiner=PeelJoiner.LoadPinned(joinerTable);
        cancellationToken.ThrowIfCancellationRequested();
    }

    public static PeelRecognizer Open(string modelDirectory,CancellationToken cancellationToken=default)
        =>new PeelRecognizer(modelDirectory,cancellationToken);

    public PeelRecognitionResult Recognize(ReadOnlySpan<float> normalizedMono16k,CancellationToken cancellationToken=default)
        =>RecognizeCore(normalizedMono16k,cancellationToken,null,4);

    internal PeelRecognitionResult RecognizeCore(ReadOnlySpan<float> pcm,CancellationToken cancellationToken,
        IPeelRecognitionTrace? trace,int cacheCapacity)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if(pcm.Length<MinimumSamples||pcm.Length>MaximumSamples)
            throw new ArgumentOutOfRangeException(nameof(pcm),"Normalized mono16k sample count outside supported bounds.");
        if(cacheCapacity!=0&&cacheCapacity!=4)throw new ArgumentOutOfRangeException(nameof(cacheCapacity));
        if(Interlocked.CompareExchange(ref busy,1,0)!=0)
            throw new InvalidOperationException("This recognizer already has an active request.");
        try
        {
            for(int p=0;p<pcm.Length;p++)
            {
                if((p&1023)==0)cancellationToken.ThrowIfCancellationRequested();
                float value=pcm[p];
                if(!float.IsFinite(value)||value<-1f||value>1f)
                    throw new ArgumentException("PCM must contain finite normalized samples.",nameof(pcm));
            }
            int frames=PeelFbank.FrameCount(pcm.Length);
            Check(frames>=PeelEncoderStem.MinFrames&&frames<=PeelEncoderStem.MaxFrames,"Frontend shape out of bounds.");
            var features=new float[checked(frames*PeelFbank.Bins)];
            for(int first=0;first<frames;first+=32)
            {
                cancellationToken.ThrowIfCancellationRequested();
                frontend.RunRows(pcm,features,first,Math.Min(first+32,frames));
            }
            cancellationToken.ThrowIfCancellationRequested();
            var enc=encoder.Run(features,new long[]{frames},frames,cancellationToken,trace);
            int expectedFrames=PeelFinalEncoderAssembly.OutputFrames(PeelEncoderStem.Shapes(frames).H2);
            Check(enc.Lengths.Length==1&&enc.Lengths[0]==expectedFrames&&enc.Output.Length==checked(expectedFrames*512),
                "Final physical/valid output shape mismatch.");
            var d=new PeelCachedDecoder.Session(decoder,cacheCapacity,PeelDecoderMath.OrtCpu1232X64);
            var j=new PeelJoiner.Session(joiner);
            Span<long> context=stackalloc long[3];context[0]=-1;context[1]=-1;context[2]=0;
            Span<long> before=stackalloc long[3];
            Span<float> hidden=stackalloc float[512];
            Span<float> logits=stackalloc float[VocabularySize];
            var tokens=new PeelToken[expectedFrames];int emitted=0;
            for(int t=0;t<expectedFrames;t++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var row=enc.Output.AsSpan(t*512,512);
                foreach(float value in row)Check(float.IsFinite(value),"Invalid encoder output.");
                if(trace is not null)context.CopyTo(before);
                d.Run(context,hidden,1,Q);
                j.Run(row,hidden,logits,1,Q,PeelDotBackend.Scalar);
                int token=0;Check(float.IsFinite(logits[0]),"Invalid decoder logit.");
                for(int i=1;i<logits.Length;i++)
                {
                    Check(float.IsFinite(logits[i]),"Invalid decoder logit.");
                    if(logits[i]>logits[token])token=i;
                }
                if(token!=0&&token!=7)
                {
                    tokens[emitted++]=new PeelToken(token,t);
                    context[0]=context[1];context[1]=context[2];context[2]=token;
                }
                trace?.Decoder(t,before,row,d,hidden,logits,token,context);
            }
            cancellationToken.ThrowIfCancellationRequested();
            if(emitted!=tokens.Length)Array.Resize(ref tokens,emitted);
            return new PeelRecognitionResult(expectedFrames,tokens);
        }
        finally{Volatile.Write(ref busy,0);}
    }
    static (byte[] Q,float S,byte Z) Dql(ReadOnlySpan<float> x)
    {
        float lo=0,hi=0;foreach(float v in x){lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);}
        float s=lo==hi?1f:(hi-lo)/255f;byte z=(byte)Math.Clamp(MathF.Round(-lo/s,MidpointRounding.ToEven),0,255);
        var q=new byte[x.Length];for(int i=0;i<q.Length;i++)q[i]=(byte)Math.Clamp(MathF.Round(x[i]/s,MidpointRounding.ToEven)+z,0,255);
        return(q,s,z);
    }
    delegate void RunBlock(ReadOnlySpan<float> x,ReadOnlySpan<byte> mask,int t,int b,Span<float> p,Span<float> w,Span<float> y);
    static RunBlock Bind(int layer,PeelBlockFeedForwards f,PeelStage0AttentionConvLayer a)
    {
        return layer switch {
            1 => new PeelFullSecondBlock.Session(new PeelFullSecondBlock(f,a),MP).Run,
            2 => new PeelStage1Layer0.Session(new PeelStage1Layer0(f,a),MP).Run,
            3 => new PeelStage1Layer1.Session(new PeelStage1Layer1(f,a),MP).Run,
            4 => new PeelStage2Layer0.Session(new PeelStage2Layer0(f,a),MP).Run,
            5 => new PeelStage2Layer1.Session(new PeelStage2Layer1(f,a),MP).Run,
            6 => new PeelStage2Layer2.Session(new PeelStage2Layer2(f,a),MP).Run,
            7 => new PeelStage3Layer0.Session(new PeelStage3Layer0(f,a),MP).Run,
            8 => new PeelStage3Layer1.Session(new PeelStage3Layer1(f,a),MP).Run,
            9 => new PeelStage3Layer2.Session(new PeelStage3Layer2(f,a),MP).Run,
            10 => new PeelStage3Layer3.Session(new PeelStage3Layer3(f,a),MP).Run,
            11 => new PeelStage4Layer0.Session(new PeelStage4Layer0(f,a),MP).Run,
            12 => new PeelStage4Layer1.Session(new PeelStage4Layer1(f,a),MP).Run,
            13 => new PeelStage4Layer2.Session(new PeelStage4Layer2(f,a),MP).Run,
            14 => new PeelStage5Layer0.Session(new PeelStage5Layer0(f,a),MP).Run,
            15 => new PeelStage5Layer1.Session(new PeelStage5Layer1(f,a),MP).Run,
            _=>throw new ArgumentOutOfRangeException(nameof(layer))};
    }
    private sealed class Encoder
    {
        readonly PeelEncoderStem.Session stem;
        readonly PeelConvNext.Session conv;
        readonly PeelEncoderProjection.Session projection;
        readonly PeelStage0AttentionConvLayer.Session a0;
        readonly PeelFeedForward.Session f01;
        readonly PeelFirstFf2Midpoint.Session f02;
        readonly PeelFirstFf3Terminal.Session f03;
        readonly RunBlock?[] blocks=new RunBlock?[16];
        readonly PeelEncoderTransition?[] tr=new PeelEncoderTransition?[6];
        readonly PeelFinalEncoderAssembly final;
        internal Encoder(string directory,CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var table=PeelPinnedModelTensors.Open(PeelPinnedGraph.Encoder,directory,cancellationToken);
            Check(table.Count==1382,"One authenticated original encoder table");
            cancellationToken.ThrowIfCancellationRequested();
            PeelInitialTensorData.VerifyGraphConstants(table);
            stem=new(PeelEncoderStem.LoadPinned(table),PeelStemConvMath.OrtCpu1232X64Node27Activation);
            conv=new(PeelConvNext.LoadPinned(table),PeelConvNextMath.OrtCpu1232X64);
            projection=new(PeelEncoderProjection.LoadPinned(table),PeelProjectionMath.OrtCpu1232X64);
            cancellationToken.ThrowIfCancellationRequested();
            var bank=PeelCompactPositionBank.CreatePinned(table);
            var originalAc=PeelStage0AttentionConvLayer.LoadStage0Pinned(table,bank,0);
            a0=new(originalAc);f01=new(PeelFeedForward.LoadStage0Pinned(table,79),MP);
            f02=new(PeelFirstFf2Midpoint.LoadStage0Pinned(table),MP);f03=new(PeelFirstFf3Terminal.LoadStage0Pinned(table),MP);
            cancellationToken.ThrowIfCancellationRequested();
            var a1=PeelStage0AttentionConvLayer.LoadStage0Pinned(table,bank,1);
            var f1=PeelBlockFeedForwards.LoadStage0Pinned(table,359);
            Check(a1.Layer==1&&a1.Width==192&&a1.HeadCount==4&&f1.Width==192&&f1.BlockStart==359,"Direct stage0 second identity");
            blocks[1]=Bind(1,f1,a1);
            int layer=2;for(int s=1;s<6;s++)for(int i=0;i<Depth[s];i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                PeelStage0AttentionConvLayer a;
                PeelBlockFeedForwards f;
                switch(layer)
                {
                    case 2: case 3:
                        a=PeelStage0AttentionConvLayer.LoadStage1Pinned(table,bank,layer);
                        f=PeelBlockFeedForwards.LoadStage1Pinned(table,Starts[layer]);
                        break;
                    case 4: case 5: case 6:
                        a=PeelStage0AttentionConvLayer.LoadStage2Pinned(table,bank,layer);
                        f=PeelBlockFeedForwards.LoadStage2Pinned(table,Starts[layer]);
                        break;
                    case 7:
                        a=PeelStage0AttentionConvLayer.LoadStage3Pinned(table,bank,layer);
                        f=PeelBlockFeedForwards.LoadStage3Pinned(table,Starts[layer]);
                        break;
                    case 8: case 9: case 10:
                        a=PeelStage0AttentionConvLayer.LoadStage3TailPinned(table,bank,layer);
                        f=PeelBlockFeedForwards.LoadStage3TailPinned(table,Starts[layer]);
                        break;
                    case 11:
                        _=PeelStage4Layer0.LoadPinned(table,bank,out f,out a);
                        break;
                    case 12:
                        _=PeelStage4Layer1.LoadPinned(table,bank,out f,out a);
                        break;
                    case 13:
                        _=PeelStage4Layer2.LoadPinned(table,bank,out f,out a);
                        break;
                    case 14: case 15:
                        a=PeelStage0AttentionConvLayer.LoadStage5Pinned(table,bank,layer);
                        f=PeelBlockFeedForwards.LoadStage5Pinned(table,Starts[layer]);
                        break;
                    default: throw new ArgumentOutOfRangeException(nameof(layer));
                }
                Check(a.Layer==layer&&a.Width==Width[s]&&a.HeadCount==(s==3?8:4)&&f.Width==Width[s]&&f.BlockStart==Starts[layer],"Model identity");
                blocks[layer]=Bind(layer,f,a);layer++;
            }
            Check(layer==16,"All sixteen encoder layers loaded");
            cancellationToken.ThrowIfCancellationRequested();
            tr[1]=PeelEncoderTransition.LoadStage1Pinned(table,1);
            tr[2]=PeelEncoderTransition.LoadStage1Pinned(table,2);
            tr[3]=PeelEncoderTransition.LoadStage2Pinned(table,3);
            _=PeelStage4ToStage5.LoadPinned(table,out var stage4,out var stage5);
            tr[4]=stage4;tr[5]=stage5;
            for(int j=1;j<6;j++)Check(tr[j]!.Width==Width[j]&&tr[j]!.Factor==Factors[j],"Transition identity");
            final=PeelFinalEncoderAssembly.LoadStage5Pinned(table);
            cancellationToken.ThrowIfCancellationRequested();
        }
        internal (float[] Output,long[] Lengths) Run(float[] x,long[] lens,int F,CancellationToken cancellationToken,IPeelRecognitionTrace? trace)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int U=PeelEncoderStem.Shapes(F).H2,b=lens.Length,n=checked(U*b),plane=checked(U*PF);
            Check(U==(F-7)/2&&b>0&&x.Length==checked(F*b*80)&&lens.All(n0=>n0>=9&&n0<=F),"Actual variable feature/encoder shapes");
            trace?.Encoder("x",x);var valid=lens.Select(n0=>(n0-7)/2).ToArray();trace?.Encoder("181",valid);
            var fullMask=new bool[n];for(int j=0;j<b;j++)for(int t=0;t<U;t++)fullMask[j*U+t]=t>=valid[j];
            byte[] invalid=MemoryMarshal.AsBytes(fullMask.AsSpan()).ToArray();trace?.Encoder("fullmask",invalid);
            var yStem=new float[PC*plane];var y55=new float[b*PC*plane];
            for(int j=0;j<b;j++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Check(stem.Run(x.AsSpan(j*F*80,F*80),yStem,F)==U,"Native stage0 stem");
                cancellationToken.ThrowIfCancellationRequested();
                Check(conv.Run(yStem,y55.AsSpan(j*PC*plane,PC*plane),U)==U,"Native stage0 ConvNext");
            }
            trace?.Encoder("55",y55);var packed=b==1?y55:new float[y55.Length];
            if(b!=1)
                for(int c=0;c<PC;c++)for(int j=0;j<b;j++)y55.AsSpan(j*PC*plane+c*plane,plane).CopyTo(packed.AsSpan(c*b*plane+j*plane,plane));
            cancellationToken.ThrowIfCancellationRequested();
            var proj=new float[n*C0];
            if(trace is null)projection.Run(packed,proj,n,Q);
            else
            {
                var diag=new PeelEncoderProjection.Diagnostics(n);
                var p0=projection.RunDiagnostic(packed,proj,n,Q,diag);
                trace.Encoder("67q",diag.Quantized);trace.Encoder("67s",new[]{p0.Scale});trace.Encoder("67z",new[]{checked((byte)p0.ZeroPoint)});
            }
            var current=b==1?proj:new float[proj.Length];
            if(b!=1)
                for(int j=0;j<b;j++)for(int t=0;t<U;t++)proj.AsSpan((j*U+t)*C0,C0).CopyTo(current.AsSpan((t*b+j)*C0,C0));
            trace?.Encoder("77",current);
            if(trace is not null)
            {
                var q78=Dql(current);trace.Encoder("78q",q78.Q);trace.Encoder("78s",new[]{q78.S});trace.Encoder("78z",new[]{q78.Z});
            }
            int h=current.Length;float[] entry=new float[h],work=new float[4*h],prob=new float[4*b*U*U];
            Span<float> tmp=work.AsSpan(0,h),cw=work.AsSpan(h,3*h);
            cancellationToken.ThrowIfCancellationRequested();
            f01.Run(current,entry,n,Q);a0.RunFirst(current,entry,invalid,U,b,prob,cw,tmp,PeelDotBackend.Scalar);
            cancellationToken.ThrowIfCancellationRequested();
            f02.Run(tmp,current,entry,n,Q);a0.RunSecond(entry,invalid,U,b,prob,cw,tmp,PeelDotBackend.Scalar);f03.Run(tmp,current,entry,n,Q);
            var terminal=current;current=entry;trace?.Encoder("358",current);
            cancellationToken.ThrowIfCancellationRequested();
            blocks[1]!(current,invalid,U,b,prob,work,terminal);trace?.Encoder("611",terminal);
            cancellationToken.ThrowIfCancellationRequested();
            PeelEncoderTransition t1=tr[1]!;int tcur=t1.DownFrames(U);var retained=new float[t1.FullElements(U,b)];
            t1.ChannelTransform(terminal,retained,U,b);trace?.Encoder("622",retained);
            current=new float[t1.DownElements(U,b)];t1.WeightedDownsample(retained,current,U,b,PeelTransitionReduction.OrtCpu1232);trace?.Encoder("639",current);
            var mask1=new bool[b*tcur];PeelEncoderTransition.SliceFullMask(fullMask,mask1,U,b,2);invalid=MemoryMarshal.AsBytes(mask1.AsSpan()).ToArray();trace?.Encoder("742",invalid);
            float[]? full3=null,full4=null;int layer=2;
            for(int s=1;s<6;s++)
            {
                Check(tcur==(U+Factors[s]-1)/Factors[s]&&current.Length==tcur*b*Width[s],"Native stage lattice");int count=current.Length;
                float[] next=new float[count];work=new float[4*count];prob=new float[(s==3?8:4)*b*tcur*tcur];
                for(int i=0;i<Depth[s];i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if(trace is not null)
                    {
                        string prefix=$"S{s}L{i}";trace.Encoder(prefix+":input",current);trace.Encoder(prefix+":mask",invalid);
                    }
                    blocks[layer]!(current,invalid,tcur,b,prob,work,next);
                    if(trace is not null)
                    {
                        string prefix=$"S{s}L{i}";trace.Encoder(prefix+":prob",prob);trace.Encoder(prefix+":out",next);
                    }
                    (current,next)=(next,current);layer++;
                }
                if(s==5)break;
                cancellationToken.ThrowIfCancellationRequested();
                string? tag=trace is null?null:$"S{s+1}TR";
                trace?.Encoder(tag+":infull",retained);trace?.Encoder(tag+":interm",current);
                PeelEncoderTransition prev=tr[s]!,after=tr[s+1]!;
                var combined=retained;prev.CombineUpsampled(retained,current,combined,U,b);trace?.Encoder(tag+":combined",combined);
                if(s==3){full3=combined;trace?.Encoder("3078",full3);}
                if(s==4){full4=combined;trace?.Encoder("3887",full4);}
                retained=new float[after.FullElements(U,b)];after.ChannelTransform(combined,retained,U,b);trace?.Encoder(tag+":ret",retained);
                current=new float[after.DownElements(U,b)];after.WeightedDownsample(retained,current,U,b,PeelTransitionReduction.OrtCpu1232);trace?.Encoder(tag+":coarse",current);
                tcur=after.DownFrames(U);var m=new bool[tcur*b];PeelEncoderTransition.SliceFullMask(fullMask,m,U,b,after.Factor);
                invalid=MemoryMarshal.AsBytes(m.AsSpan()).ToArray();trace?.Encoder(tag+":mask",invalid);
            }
            Check(layer==16&&full3!=null&&full4!=null&&tcur==PeelFinalEncoderAssembly.OutputFrames(U),"All sixteen native layers and transitions");
            trace?.Encoder("3888",retained);trace?.Encoder("4421",current);
            cancellationToken.ThrowIfCancellationRequested();
            int finalCount=PeelFinalEncoderAssembly.WorkspaceElements(U,b);var assembled=new float[finalCount];var raw=trace is null?Array.Empty<float>():new float[finalCount];var output=new float[finalCount];var outLens=new long[b];var qb=trace is null?Array.Empty<byte>():new byte[finalCount];
            var fq=final.Run(current,retained,full4!,full3!,valid,U,b,output,outLens,Q,assembled,raw,qb);
            trace?.Encoder("4464",assembled);trace?.Encoder("4465",raw);trace?.Encoder("4466",output);trace?.Encoder("4469",outLens);
            trace?.Encoder("final:q",qb);trace?.Encoder("final:s",new[]{fq.Scale});trace?.Encoder("final:z",new[]{checked((byte)fq.Zero)});
            trace?.Encoder("x",x);
            cancellationToken.ThrowIfCancellationRequested();
            return(output,outLens);
        }
    }
}

using System;
using System.IO;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal static partial class PeelStage3TailPinnedData
{
    internal readonly record struct Affine(int In,int Out,sbyte[] W,float[] S,float[]? B,string SumSha)
    {
        internal float[] Bias=>B??throw new InvalidDataException("Missing authenticated affine bias.");
    }
    private static Affine Read(PeelPinnedModelTensors t,int input,int output,string w,string rawW,string normW,
        string z,string rawZ,string s,string rawS,string? b,string? rawB,string sum)
    {
        _=PeelDirectTensorLayouts.Require(t,z,PeelTensorType.Int8,rawZ,output);
        var weights=PeelDirectTensorLayouts.Matrix(t,w,z,input,output,rawW,normW);
        var scale=PeelDirectTensorLayouts.Floats(t,s,rawS,output);
        var bias=b is null?null:PeelDirectTensorLayouts.Floats(t,b,rawB??throw new InvalidDataException("Bias identity absent."),output);
        return new(input,output,weights,scale,bias,sum);
    }
    internal static void VerifySums(ReadOnlySpan<int> sums,Affine p)
    {
        if(sums.Length!=p.Out)throw new InvalidDataException("Derived affine sum shape.");
        PeelDirectTensorLayouts.Verify(MemoryMarshal.AsBytes(sums),p.SumSha,"Stage3 weight sums");
    }
    internal static int Start(int layer)=>layer switch
    {
        8=>2298,9=>2551,10=>2804,
        _=>throw new ArgumentOutOfRangeException(nameof(layer))
    };
    internal static int LayerForStart(int start)=>start switch
    {
        2298=>8,2551=>9,2804=>10,
        _=>throw new ArgumentOutOfRangeException(nameof(start))
    };
    private static int LayerForNode(int node)=>node switch
    {
        >=2298 and <2551=>8,>=2551 and <2804=>9,>=2804 and <3057=>10,
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static int StartForNode(int node)=>Start(LayerForNode(node));
    internal static Affine Load(PeelPinnedModelTensors t,int node)=>LayerForNode(node) switch
    {
        8=>Load8(t,node),9=>Load9(t,node),10=>Load10(t,node),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static float[] Mid(PeelPinnedModelTensors t,int layer)=>layer switch
    {
        8=>Mid8(t),9=>Mid9(t),10=>Mid10(t),
        _=>throw new ArgumentOutOfRangeException(nameof(layer))
    };
    internal static float[] NormBias(PeelPinnedModelTensors t,int layer)=>layer switch
    {
        8=>NormBias8(t),9=>NormBias9(t),10=>NormBias10(t),
        _=>throw new ArgumentOutOfRangeException(nameof(layer))
    };
    internal static float NormScale(PeelPinnedModelTensors t,int layer)=>layer switch
    {
        8=>NormScale8(t),9=>NormScale9(t),10=>NormScale10(t),
        _=>throw new ArgumentOutOfRangeException(nameof(layer))
    };
    internal static float[] TerminalBypass(PeelPinnedModelTensors t,int layer)=>layer switch
    {
        8=>TerminalBypass8(t),9=>TerminalBypass9(t),10=>TerminalBypass10(t),
        _=>throw new ArgumentOutOfRangeException(nameof(layer))
    };
    internal static float[] DepthW(PeelPinnedModelTensors t,int node)=>LayerForNode(node) switch
    {
        8=>DepthW8(t,node),9=>DepthW9(t,node),10=>DepthW10(t,node),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
    internal static float[] DepthB(PeelPinnedModelTensors t,int node)=>LayerForNode(node) switch
    {
        8=>DepthB8(t,node),9=>DepthB9(t,node),10=>DepthB10(t,node),
        _=>throw new ArgumentOutOfRangeException(nameof(node))
    };
}

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage3TailPinned(PeelPinnedModelTensors t,int node)
    {
        int b0=PeelStage3TailPinnedData.StartForNode(node);
        if((node-b0) is not (1 or 162 or 230))throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage3TailPinnedData.Load(t,node);var b=PeelStage3TailPinnedData.Load(t,node+11);
        if(a.In!=512||b.In!=a.Out||b.Out!=a.In)throw new InvalidDataException("Stage3 FF shape.");
        var result=new PeelFeedForward(a.In,a.Out,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3TailPinnedData.VerifySums(result.sum1,a);PeelStage3TailPinnedData.VerifySums(result.sum2,b);
        return result;
    }
}
internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage3TailPinned(PeelPinnedModelTensors t,int node)
    {
        int layer=PeelStage3TailPinnedData.LayerForStart(node-176);
        return new(node,512,PeelStage3TailPinnedData.Mid(t,layer));
    }
}
internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage3TailPinned(PeelPinnedModelTensors t,int node)
    {
        int layer=PeelStage3TailPinnedData.LayerForStart(node-244);
        return new(node,512,PeelStage3TailPinnedData.NormBias(t,layer),PeelStage3TailPinnedData.NormScale(t,layer),PeelStage3TailPinnedData.TerminalBypass(t,layer));
    }
}
internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage3TailPinned(PeelPinnedModelTensors t,int start)
    {
        _=PeelStage3TailPinnedData.LayerForStart(start);
        return new(start,PeelFeedForward.LoadStage3TailPinned(t,start+1),PeelFeedForward.LoadStage3TailPinned(t,start+162),
            PeelFeedForward.LoadStage3TailPinned(t,start+230),PeelMidpointBypass.LoadStage3TailPinned(t,start+176),PeelBlockTerminalNorm.LoadStage3TailPinned(t,start+244));
    }
}
internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage3TailPinned(PeelPinnedModelTensors t,int layer)
    {
        int start=PeelStage3TailPinnedData.Start(layer);
        var a=PeelStage3TailPinnedData.Load(t,start+39);
        var result=new PeelQueryKeyProjection(512,8,a.W,a.S,a.Bias);
        PeelStage3TailPinnedData.VerifySums(result.sum,a);return result;
    }
}
internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage3TailPinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        int start=PeelStage3TailPinnedData.Start(layer);
        ArgumentNullException.ThrowIfNull(bank);
        var a=PeelStage3TailPinnedData.Load(t,start+38);
        if(a.B is not null)throw new InvalidDataException("Unexpected positional bias.");
        var result=new PeelCompactPositionalProjection(bank,a.W,a.S);
        PeelStage3TailPinnedData.VerifySums(result.sums,a);return result;
    }
}
internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage3TailPinned(PeelPinnedModelTensors t,int layer)
    {
        int start=PeelStage3TailPinnedData.Start(layer);
        var a=PeelStage3TailPinnedData.Load(t,start+15);var b=PeelStage3TailPinnedData.Load(t,start+105);
        var result=new PeelNonlinearAttention(512,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3TailPinnedData.VerifySums(result.isum,a);PeelStage3TailPinnedData.VerifySums(result.osum,b);return result;
    }
}
internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage3TailPinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        int start=PeelStage3TailPinnedData.Start(layer);
        if(branch is not (0 or 1))throw new ArgumentOutOfRangeException(nameof(branch));
        var a=PeelStage3TailPinnedData.Load(t,start+(branch==0?108:179));var b=PeelStage3TailPinnedData.Load(t,start+(branch==0?129:197));
        var result=new PeelStandardAttention(512,a.W,a.S,a.Bias,b.W,b.S,b.Bias);
        PeelStage3TailPinnedData.VerifySums(result.sumi,a);PeelStage3TailPinnedData.VerifySums(result.sumo,b);return result;
    }
}
internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage3TailPinned(PeelPinnedModelTensors t,int node)
    {
        int start=PeelStage3TailPinnedData.StartForNode(node);
        if((node-start) is not (132 or 159 or 200 or 227))throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage3TailPinnedData.Load(t,node);
        var result=new PeelConvAffine(node,a.In,a.Out,a.W,a.S,a.Bias);
        PeelStage3TailPinnedData.VerifySums(result.weightSum,a);return result;
    }
}
internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage3TailPinned(PeelPinnedModelTensors t,int node)
    {
        int start=PeelStage3TailPinnedData.StartForNode(node);
        if((node-start) is not (148 or 216))throw new ArgumentOutOfRangeException(nameof(node));
        return new(node,512,15,PeelStage3TailPinnedData.DepthW(t,node),PeelStage3TailPinnedData.DepthB(t,node));
    }
}
internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage3TailPinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        int start=PeelStage3TailPinnedData.Start(layer);
        if(branch is not (0 or 1))throw new ArgumentOutOfRangeException(nameof(branch));
        int i=start+(branch==0?132:200),o=start+(branch==0?159:227),d=start+(branch==0?148:216),r=start+(branch==0?161:229);
        return new(512,15,PeelConvAffine.LoadStage3TailPinned(t,i),PeelConvAffine.LoadStage3TailPinned(t,o),
            PeelDepthwise.LoadStage3TailPinned(t,d),i,o,d,r);
    }
}
internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage3TailPinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        _=PeelStage3TailPinnedData.Start(layer);
        return new(layer,PeelQueryKeyProjection.LoadStage3TailPinned(t,layer),PeelCompactPositionalProjection.LoadStage3TailPinned(t,bank,layer),
            PeelNonlinearAttention.LoadStage3TailPinned(t,layer),PeelStandardAttention.LoadStage3TailPinned(t,layer,0),PeelStandardAttention.LoadStage3TailPinned(t,layer,1),
            PeelConvReferenceStage0.LoadStage3TailPinned(t,layer,0),PeelConvReferenceStage0.LoadStage3TailPinned(t,layer,1));
    }
}

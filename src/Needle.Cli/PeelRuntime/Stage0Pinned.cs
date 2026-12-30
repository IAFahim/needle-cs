using System;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelFeedForward
{
    internal static PeelFeedForward LoadStage0Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node!=79&&node!=268&&node!=336&&node!=360&&node!=521&&node!=589)
            throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage0TensorData.Affine(t,node);var b=PeelStage0TensorData.Affine(t,node+11);
        if(a.Input!=192||a.Output!=b.Input||b.Output!=192)throw new InvalidOperationException("Unexpected C192 FF identities.");
        return new PeelFeedForward(a.Input,a.Output,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}

internal sealed partial class PeelMidpointBypass
{
    internal static PeelMidpointBypass LoadStage0Pinned(PeelPinnedModelTensors t,int node)
        =>node switch
        {
            282=>new(node,192,PeelStage0TensorData.Learned(t,"282")),
            535=>new(node,192,PeelStage0TensorData.Learned(t,"535")),
            _=>throw new ArgumentOutOfRangeException(nameof(node))
        };
}

internal sealed partial class PeelFirstFf2Midpoint
{
    internal static PeelFirstFf2Midpoint LoadStage0Pinned(PeelPinnedModelTensors t)
        =>new(PeelFeedForward.LoadStage0Pinned(t,268),PeelMidpointBypass.LoadStage0Pinned(t,282));
}

internal sealed partial class PeelFirstTerminalNorm
{
    internal static PeelFirstTerminalNorm LoadStage0Pinned(PeelPinnedModelTensors t)
        =>new(PeelStage0TensorData.Learned(t,"350:bias"),PeelStage0TensorData.Learned(t,"350:scale")[0],PeelStage0TensorData.Learned(t,"350:bypass"));
}

internal sealed partial class PeelFirstFf3Terminal
{
    internal static PeelFirstFf3Terminal LoadStage0Pinned(PeelPinnedModelTensors t)
        =>new(PeelFeedForward.LoadStage0Pinned(t,336),PeelFirstTerminalNorm.LoadStage0Pinned(t));
}

internal sealed partial class PeelBlockTerminalNorm
{
    internal static PeelBlockTerminalNorm LoadStage0Pinned(PeelPinnedModelTensors t,int node)
        =>node==603?new(node,192,PeelStage0TensorData.Learned(t,"603:bias"),PeelStage0TensorData.Learned(t,"603:scale")[0],PeelStage0TensorData.Learned(t,"603:bypass")):
            throw new ArgumentOutOfRangeException(nameof(node));
}

internal sealed partial class PeelBlockFeedForwards
{
    internal static PeelBlockFeedForwards LoadStage0Pinned(PeelPinnedModelTensors t,int blockStart)
    {
        if(blockStart!=359)throw new ArgumentOutOfRangeException(nameof(blockStart));
        return new(blockStart,PeelFeedForward.LoadStage0Pinned(t,360),PeelFeedForward.LoadStage0Pinned(t,521),PeelFeedForward.LoadStage0Pinned(t,589),
            PeelMidpointBypass.LoadStage0Pinned(t,535),PeelBlockTerminalNorm.LoadStage0Pinned(t,603));
    }
}

internal sealed partial class PeelQueryKeyProjection
{
    internal static PeelQueryKeyProjection LoadStage0Pinned(PeelPinnedModelTensors t,int layer)
    {
        int n=layer switch {0=>127,1=>398,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage0TensorData.Affine(t,n);
        return new(192,4,a.W,a.S,a.B);
    }
}

internal sealed partial class PeelCompactPositionalProjection
{
    internal static PeelCompactPositionalProjection LoadStage0Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        int n=layer switch {0=>126,1=>397,_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage0TensorData.Affine(t,n);
        return new(bank,a.W,a.S);
    }
}

internal sealed partial class PeelNonlinearAttention
{
    internal static PeelNonlinearAttention LoadStage0Pinned(PeelPinnedModelTensors t,int layer)
    {
        (int i,int o)=layer switch {0=>(93,211),1=>(374,464),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage0TensorData.Affine(t,i);var b=PeelStage0TensorData.Affine(t,o);
        return new(192,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}

internal sealed partial class PeelStandardAttention
{
    internal static PeelStandardAttention LoadStage0Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o)=(layer,branch) switch {(0,0)=>(214,235),(0,1)=>(285,303),(1,0)=>(467,488),(1,1)=>(538,556),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        var a=PeelStage0TensorData.Affine(t,i);var b=PeelStage0TensorData.Affine(t,o);
        return new(192,a.W,a.S,a.B,b.W,b.S,b.B);
    }
}

internal sealed partial class PeelConvAffine
{
    internal static PeelConvAffine LoadStage0Pinned(PeelPinnedModelTensors t,int node)
    {
        if(node!=238&&node!=265&&node!=306&&node!=333&&node!=491&&node!=518&&node!=559&&node!=586)
            throw new ArgumentOutOfRangeException(nameof(node));
        var a=PeelStage0TensorData.Affine(t,node);
        return new(node,a.Input,a.Output,a.W,a.S,a.B);
    }
}

internal sealed partial class PeelDepthwise
{
    internal static PeelDepthwise LoadStage0Pinned(PeelPinnedModelTensors t,int node)
    {
        var a=PeelStage0TensorData.Depth(t,node);return new(node,192,31,a.W,a.B);
    }
}

internal sealed partial class PeelConvReferenceStage0
{
    internal static PeelConvReferenceStage0 LoadStage0Pinned(PeelPinnedModelTensors t,int layer,int branch)
    {
        (int i,int o,int d,int r)=(layer,branch) switch {(0,0)=>(238,265,254,267),(0,1)=>(306,333,322,335),(1,0)=>(491,518,507,520),(1,1)=>(559,586,575,588),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        return new(192,31,PeelConvAffine.LoadStage0Pinned(t,i),PeelConvAffine.LoadStage0Pinned(t,o),PeelDepthwise.LoadStage0Pinned(t,d),i,o,d,r);
    }
}

internal sealed partial class PeelStage0AttentionConvLayer
{
    internal static PeelStage0AttentionConvLayer LoadStage0Pinned(PeelPinnedModelTensors t,PeelCompactPositionBank bank,int layer)
    {
        if(layer!=0&&layer!=1)throw new ArgumentOutOfRangeException(nameof(layer));
        return new(layer,PeelQueryKeyProjection.LoadStage0Pinned(t,layer),PeelCompactPositionalProjection.LoadStage0Pinned(t,bank,layer),
            PeelNonlinearAttention.LoadStage0Pinned(t,layer),PeelStandardAttention.LoadStage0Pinned(t,layer,0),PeelStandardAttention.LoadStage0Pinned(t,layer,1),
            PeelConvReferenceStage0.LoadStage0Pinned(t,layer,0),PeelConvReferenceStage0.LoadStage0Pinned(t,layer,1));
    }
}

using System;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal static class PeelConvSwooshR
{
    internal const int MaxRows=1496;
    internal const int ScratchBytes=0;
    internal static int ChannelsForActivation(int node)=>node switch
    {
        256 or 324 or 509 or 577=>192,
        804 or 872 or 1057 or 1125 or 4066 or 4134 or 4319 or 4387=>256,
        1373 or 1441 or 1626 or 1694 or 1879 or 1947 or 3257 or 3325 or 3510 or 3578 or 3763 or 3831=>384,
        2195 or 2263 or 2448 or 2516 or 2701 or 2769 or 2954 or 3022=>512,
        _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown pinned conv SwooshR start node.")
    };
    internal static int ChannelsForResidual(int node)
    {
        if(node<267||node>4398)throw new ArgumentOutOfRangeException(nameof(node));
        return ChannelsForActivation(node-11);
    }
    private static void Validate(int c,int rows,ReadOnlySpan<float> x)
    {
        if(rows<1||rows>MaxRows||x.Length!=rows*c)
            throw new ArgumentException("Expected single-batch T,1,C matrix.");
        foreach(float v in x)
            if(!float.IsFinite(v))throw new ArgumentException("Expected finite features.");
    }
    private static void DiagnosticShape(ReadOnlySpan<float> x,Span<float> y,
        Span<float> shift,Span<float> safe,Span<byte> overflow)
    {
        if((!shift.IsEmpty&&(shift.Length!=x.Length||x.Overlaps(shift)||y.Overlaps(shift)))||
            (!safe.IsEmpty&&(safe.Length!=x.Length||x.Overlaps(safe)||y.Overlaps(safe)||shift.Overlaps(safe)))||
            (!overflow.IsEmpty&&(overflow.Length!=x.Length||MemoryMarshal.AsBytes(x).Overlaps(overflow)||
            MemoryMarshal.AsBytes(y).Overlaps(overflow)||MemoryMarshal.AsBytes(shift).Overlaps(overflow)||
            MemoryMarshal.AsBytes(safe).Overlaps(overflow))))
            throw new ArgumentException("Unexpected or aliased activation diagnostics.");
    }
    private static void ActivateCore(ReadOnlySpan<float> x,Span<float> y,
        Span<float> shift,Span<float> safe,Span<byte> overflow)
    {
        bool sh=!shift.IsEmpty,sa=!safe.IsEmpty,ov=!overflow.IsEmpty;
        for(int j=0;j<x.Length;++j)
        {
            float value=x[j];
            float z=value-1f;
            float logged=MathF.Log(MathF.Exp(z)+1f);
            bool fallback=float.IsPositiveInfinity(logged);
            float selected=fallback?z:logged;
            float result=(selected-value*0.08f)-0.3132616877555847f;
            y[j]=result;
            if(sh)shift[j]=z;
            if(sa)safe[j]=selected;
            if(ov)overflow[j]=fallback?(byte)1:(byte)0;
        }
    }
    internal static void Run(int node,ReadOnlySpan<float> x,int rows,Span<float> y,
        Span<float> shift=default,Span<float> safe=default,Span<byte> overflow=default)
    {
        Validate(ChannelsForActivation(node),rows,x);
        if(y.Length!=x.Length||x.Overlaps(y))throw new ArgumentException("Wrong or aliased activation output.");
        DiagnosticShape(x,y,shift,safe,overflow);
        ActivateCore(x,y,shift,safe,overflow);
    }
    internal static void RunInPlace(int node,Span<float> data,int rows,
        Span<float> shift=default,Span<float> safe=default,Span<byte> overflow=default)
    {
        Validate(ChannelsForActivation(node),rows,data);
        DiagnosticShape(data,data,shift,safe,overflow);
        ActivateCore(data,data,shift,safe,overflow);
    }
    private static void ResidualCore(ReadOnlySpan<float> original,ReadOnlySpan<float> biased,Span<float> result,bool vector)
    {
        int i=0;
        if(vector&&Vector.IsHardwareAccelerated)
        {
            int n=Vector<float>.Count;
            for(;i+n<=original.Length;i+=n)
            {
                var a=new Vector<float>(original.Slice(i,n));
                var b=new Vector<float>(biased.Slice(i,n));
                Vector.Add(a,b).CopyTo(result.Slice(i,n));
            }
        }
        for(;i<original.Length;++i)result[i]=original[i]+biased[i];
    }
    private static void ValidateResidual(int node,ReadOnlySpan<float> original,
        ReadOnlySpan<float> biased,int rows)
    {
        int c=ChannelsForResidual(node);
        Validate(c,rows,original);Validate(c,rows,biased);
        if(original.Overlaps(biased))throw new ArgumentException("Residual operands must have separate ownership.");
    }
    internal static void AddResidual(int node,ReadOnlySpan<float> original,ReadOnlySpan<float> biased,
        int rows,Span<float> result,bool vector=true)
    {
        ValidateResidual(node,original,biased,rows);
        if(result.Length!=original.Length||original.Overlaps(result)||biased.Overlaps(result))
            throw new ArgumentException("Wrong or aliased residual output.");
        ResidualCore(original,biased,result,vector);
    }
    internal static void AddResidualInPlace(int node,ReadOnlySpan<float> original,
        Span<float> biased,int rows,bool vector=true)
    {
        ValidateResidual(node,original,biased,rows);
        ResidualCore(original,biased,biased,vector);
    }
}

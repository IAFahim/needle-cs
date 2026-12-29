using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed class PeelFullSecondBlock
{
    internal readonly PeelBlockFeedForwards Ff;
    internal readonly PeelStage0AttentionConvLayer Attention;
    internal PeelFullSecondBlock(PeelBlockFeedForwards ff,PeelStage0AttentionConvLayer attention)
    {Ff=ff;Attention=attention;if(ff.BlockStart!=359||attention.Layer!=1||ff.Width!=192)throw new ArgumentException("Unexpected block identity.");}
    internal int TensorPlusSumPayload=>Ff.ParameterPayloadBytes+Attention.TensorPlusSumPayload;
    internal static int Workspace(int t,int b)=>checked(4*PeelStage0AttentionConvLayer.RowCount(t,b)*192);
    internal static int ProbabilityElements(int t,int b)=>PeelStage0AttentionConvLayer.ProbabilityElements(t,b);
    internal sealed class Session
    {
        private readonly PeelBlockFeedForwards.Session f;
        private readonly PeelStage0AttentionConvLayer.Session a;
        internal int PersistentRowScratch=>f.ScratchPayloadBytes+a.PersistentRowScratch;
        internal Session(PeelFullSecondBlock m,PeelFfMath math=PeelFfMath.Portable){f=new(m.Ff,math);a=new(m.Attention);}
        internal void Run(ReadOnlySpan<float>x,ReadOnlySpan<byte>mask,int t,int b,Span<float>p,Span<float>w,Span<float>y)
        {
            int rows=PeelStage0AttentionConvLayer.RowCount(t,b),n=rows*192;
            if(x.Length!=n||mask.Length!=rows||p.Length!=ProbabilityElements(t,b)||w.Length!=Workspace(t,b)||y.Length!=n||
                x.Overlaps(p)||x.Overlaps(w)||x.Overlaps(y)||p.Overlaps(w)||p.Overlaps(y)||w.Overlaps(y)||
                mask.Overlaps(MemoryMarshal.AsBytes(p))||mask.Overlaps(MemoryMarshal.AsBytes(w))||mask.Overlaps(MemoryMarshal.AsBytes(y)))
                throw new ArgumentException("Full second block shape/alias.");
            foreach(byte v in mask)if(v>1)throw new ArgumentException("Full second block binary mask.");
            const PeelDotProfile q=PeelDotProfile.LegacySaturatingPairs;
            var tmp=w.Slice(0,n);var work=w.Slice(n,3*n);
            f.RunFf1(x,y,rows,q);a.RunFirst(x,y,mask,t,b,p,work,tmp);
            f.RunFf2Midpoint(tmp,x,y,rows,q);a.RunSecond(y,mask,t,b,p,work,tmp);
            f.RunFf3Terminal(tmp,x,y,rows,q);
        }
    }
}

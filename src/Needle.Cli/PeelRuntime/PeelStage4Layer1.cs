using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelStage4Layer1
{
    internal const int C = 384;
    private readonly PeelBlockFeedForwards ff;
    private readonly PeelStage0AttentionConvLayer ac;
    internal int ParameterPayloadBytes => checked(ff.ParameterPayloadBytes + ac.TensorPlusSumPayload);
    internal static int Elements(int t, int b) => checked(PeelStage0AttentionConvLayer.RowCount(t,b)*C);
    internal static int Workspace(int t,int b) => checked(4*Elements(t,b));
    internal static int ProbabilityElements(int t,int b) => PeelStage0AttentionConvLayer.ProbabilityElements(t,b,4);

    internal PeelStage4Layer1(PeelBlockFeedForwards ff, PeelStage0AttentionConvLayer ac)
    {
        if(ff is null || ac is null || ff.BlockStart!=3360 || ff.Width!=C || ac.Layer!=12 || ac.HeadCount!=4 || ac.Width!=C)
            throw new ArgumentException("Wrong authenticated C384 second block.");
        this.ff=ff;this.ac=ac;
    }

    internal sealed class Session
    {
        private readonly PeelBlockFeedForwards.Session ff;
        private readonly PeelStage0AttentionConvLayer.Session ac;
        internal int RowScratchBytes=>checked(ff.ScratchPayloadBytes+ac.PersistentRowScratch);
        internal Session(PeelStage4Layer1 model,PeelFfMath explicitlySelected)
        {
            ArgumentNullException.ThrowIfNull(model);
            if(explicitlySelected!=PeelFfMath.OrtCpu1232X64)throw new ArgumentException("Explicit qualified C384 mathematical profile required.");
            ff=new(model.ff,explicitlySelected);ac=new(model.ac);
        }

        internal void Run(ReadOnlySpan<float> original,ReadOnlySpan<byte> mask,int t,int b,Span<float> prob,Span<float> work,Span<float> output)
        {
            int rows=PeelStage0AttentionConvLayer.RowCount(t,b),n=checked(rows*C);
            if(original.Length!=n || mask.Length!=rows || output.Length!=n || prob.Length!=ProbabilityElements(t,b) || work.Length!=Workspace(t,b) ||
               original.Overlaps(prob)||original.Overlaps(work)||original.Overlaps(output)||prob.Overlaps(work)||prob.Overlaps(output)||work.Overlaps(output)||
               mask.Overlaps(MemoryMarshal.AsBytes(output))||mask.Overlaps(MemoryMarshal.AsBytes(prob))||mask.Overlaps(MemoryMarshal.AsBytes(work)))
                throw new ArgumentException("C384 second block shape/ownership.");
            foreach(byte m in mask)if(m>1)throw new ArgumentException("C384 binary mask.");
            foreach(float x in original)if(!float.IsFinite(x))throw new ArgumentException("C384 finite original.");
            var temp=work.Slice(0,n);var shared=work.Slice(n,3*n);
            const PeelDotProfile legacy=PeelDotProfile.LegacySaturatingPairs;
            ff.RunFf1(original,output,rows,legacy);
            ac.RunFirst(original,output,mask,t,b,prob,shared,temp);
            ff.RunFf2Midpoint(temp,original,output,rows,legacy);
            ac.RunSecond(output,mask,t,b,prob,shared,temp);
            ff.RunFf3Terminal(temp,original,output,rows,legacy);
        }
    }
}

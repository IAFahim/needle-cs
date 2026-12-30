using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelStage4ToStage5
{
    private readonly PeelEncoderTransition first,second;
    internal int ParameterPayloadBytes=>checked(first.ParameterPayloadBytes+second.ParameterPayloadBytes);
    internal int ExplicitScratchBytes=>PeelEncoderTransition.ScratchPayloadBytes;
    internal int CombinedElements(int t,int b)=>first.FullElements(t,b);
    internal int TerminalElements(int t,int b)=>first.DownElements(t,b);
    internal int RetainedElements(int t,int b)=>second.FullElements(t,b);
    internal int CoarseElements(int t,int b)=>second.DownElements(t,b);
    internal int CoarseFrames(int t)=>second.DownFrames(t);

    internal PeelStage4ToStage5(PeelEncoderTransition stage4,PeelEncoderTransition stage5,PeelTransitionReduction explicitlySelected)
    {
        if(stage4 is null||stage5 is null||stage4.Stage!=4||stage4.PreviousWidth!=512||stage4.Width!=384||stage4.Factor!=4||
           stage5.Stage!=5||stage5.PreviousWidth!=384||stage5.Width!=256||stage5.Factor!=2||
           explicitlySelected!=PeelTransitionReduction.OrtCpu1232)throw new ArgumentException("Qualified stage transition identity required.");
        first=stage4;second=stage5;
    }

    internal void Run(ReadOnlySpan<float> original,ReadOnlySpan<float> terminal,ReadOnlySpan<bool> fullMask,int t,int b,
        Span<float> combined,Span<float> retained,Span<float> coarse,Span<bool> mask)
        =>RunCore(original,terminal,fullMask,t,b,combined,retained,coarse,mask,false);

    internal void RunConsumeOriginal(Span<float> original,ReadOnlySpan<float> terminal,ReadOnlySpan<bool> fullMask,int t,int b,
        Span<float> retained,Span<float> coarse,Span<bool> mask)
        =>RunCore(original,terminal,fullMask,t,b,original,retained,coarse,mask,true);

    private void RunCore(ReadOnlySpan<float> original,ReadOnlySpan<float> terminal,ReadOnlySpan<bool> fullMask,int t,int b,
        Span<float> combined,Span<float> retained,Span<float> coarse,Span<bool> mask,bool consumeOriginal)
    {
        int nf=CombinedElements(t,b),nt=TerminalElements(t,b),nr=RetainedElements(t,b),nc=CoarseElements(t,b),rows=checked(t*b),g=CoarseFrames(t);
        bool originalAlias=original.Overlaps(combined,out int offset);
        if(original.Length!=nf||terminal.Length!=nt||combined.Length!=nf||retained.Length!=nr||coarse.Length!=nc||fullMask.Length!=rows||mask.Length!=checked(b*g)||
           originalAlias!=consumeOriginal||(originalAlias&&offset!=0)||original.Overlaps(terminal)||original.Overlaps(retained)||original.Overlaps(coarse)||
           terminal.Overlaps(combined)||terminal.Overlaps(retained)||terminal.Overlaps(coarse)||combined.Overlaps(retained)||combined.Overlaps(coarse)||retained.Overlaps(coarse)||
           fullMask.Overlaps(mask)||MemoryMarshal.AsBytes(fullMask).Overlaps(MemoryMarshal.AsBytes(combined))||
           MemoryMarshal.AsBytes(fullMask).Overlaps(MemoryMarshal.AsBytes(retained))||MemoryMarshal.AsBytes(fullMask).Overlaps(MemoryMarshal.AsBytes(coarse))||
           MemoryMarshal.AsBytes(mask).Overlaps(MemoryMarshal.AsBytes(original))||MemoryMarshal.AsBytes(mask).Overlaps(MemoryMarshal.AsBytes(terminal))||
           MemoryMarshal.AsBytes(mask).Overlaps(MemoryMarshal.AsBytes(combined))||MemoryMarshal.AsBytes(mask).Overlaps(MemoryMarshal.AsBytes(retained))||
           MemoryMarshal.AsBytes(mask).Overlaps(MemoryMarshal.AsBytes(coarse)))
            throw new ArgumentException("Stage4→stage5 shape/ownership.");
        first.CombineUpsampled(original,terminal,combined,t,b);
        second.ChannelTransform(combined,retained,t,b);
        second.WeightedDownsample(retained,coarse,t,b,PeelTransitionReduction.OrtCpu1232);
        PeelEncoderTransition.SliceFullMask(fullMask,mask,t,b,second.Factor);
    }
}

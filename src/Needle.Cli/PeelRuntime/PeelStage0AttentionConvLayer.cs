using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelStage0AttentionConvLayer
{
    internal readonly int Layer;
    internal readonly PeelQueryKeyProjection Query;
    internal readonly PeelCompactPositionalProjection Position;
    internal readonly PeelNonlinearAttention Nonlinear;
    internal readonly PeelStandardAttention Standard1,Standard2;
    internal readonly PeelConvReferenceStage0 Conv1,Conv2;
    internal const int C=192,H=4;
    internal int Width=>Query.Width;
    internal int HeadCount=>Query.Heads;
    internal int TensorPlusSumPayload=>Query.Payload+Position.WeightPayload+Position.SumPayload+Nonlinear.TensorPayload+Nonlinear.SumPayload+
        Standard1.TensorPayload+Standard1.SumPayload+Standard2.TensorPayload+Standard2.SumPayload+Conv1.TensorPayload+Conv1.SumPayload+Conv2.TensorPayload+Conv2.SumPayload;
    private PeelStage0AttentionConvLayer(int layer,PeelQueryKeyProjection q,PeelCompactPositionalProjection p,PeelNonlinearAttention nl,
        PeelStandardAttention s1,PeelStandardAttention s2,PeelConvReferenceStage0 c1,PeelConvReferenceStage0 c2)
    {if(q.Heads!=(q.Width==512?8:H)||p.OutputWidth!=4*q.Heads||nl.HeadCount!=q.Heads||s1.HeadCount!=q.Heads||s2.HeadCount!=q.Heads||q.Width!=nl.Width||q.Width!=s1.Width||q.Width!=s2.Width||q.Width!=c1.Width||q.Width!=c2.Width)
        throw new ArgumentException("Inconsistent authenticated block widths/heads.");
        Layer=layer;Query=q;Position=p;Nonlinear=nl;Standard1=s1;Standard2=s2;Conv1=c1;Conv2=c2;}
    internal static PeelStage0AttentionConvLayer Load(int layer,string projectionDir,PeelCompactPositionBank bank,string nonlinearDir,
        string standard1Dir,string standard2Dir,string affineOriginal,string affineAdditional,string depthDir)
    {
        if(layer!=0&&layer!=1&&layer!=2&&layer!=3&&layer!=4&&layer!=5&&layer!=6&&layer!=7&&layer!=8&&layer!=9&&layer!=10&&layer!=11&&layer!=12&&layer!=13&&layer!=14&&layer!=15)throw new ArgumentOutOfRangeException(nameof(layer));
        ArgumentNullException.ThrowIfNull(bank);
        return new(layer,PeelQueryKeyProjection.Load(projectionDir,layer),PeelCompactPositionalProjection.Load(projectionDir,bank,layer),
            PeelNonlinearAttention.LoadLayer(nonlinearDir,layer),PeelStandardAttention.LoadBranch(standard1Dir,layer,0),PeelStandardAttention.LoadBranch(standard2Dir,layer,1),
            PeelConvReferenceStage0.LoadBranch(affineOriginal,affineAdditional,depthDir,layer,0),PeelConvReferenceStage0.LoadBranch(affineOriginal,affineAdditional,depthDir,layer,1));
    }
    internal static int RowCount(int t,int b)=>PeelConvReferenceStage0.Rows(t,b);
    internal static int Workspace(int t,int b,int width=C)
    {if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));return checked(3*RowCount(t,b)*width);}
    internal int WorkspaceElements(int t,int b)=>Workspace(t,b,Width);
    internal static int ProbabilityElements(int t,int b,int heads=H)
    {if(heads!=4&&heads!=8)throw new ArgumentOutOfRangeException(nameof(heads));return checked(checked(heads*RowCount(t,b))*t);}
    internal int ProbabilitySize(int t,int b)=>ProbabilityElements(t,b,HeadCount);
    internal sealed class Session
    {
        private readonly PeelStage0AttentionConvLayer m;
        private readonly PeelConvReferenceStage0.Session c1,c2;
        internal int PersistentRowScratch=>c1.ScratchPayload+c2.ScratchPayload;
        internal Session(PeelStage0AttentionConvLayer model){m=model;c1=new(m.Conv1);c2=new(m.Conv2);}
        private void Validate(ReadOnlySpan<float>x,ReadOnlySpan<float>ff,ReadOnlySpan<byte>mask,int t,int b,
            ReadOnlySpan<float>p,Span<float>workspace,Span<float>y,bool first)
        {
            int n=RowCount(t,b)*m.Width;
            if(x.Length!=n||ff.Length!=n||y.Length!=n||mask.Length!=t*b||p.Length!=m.ProbabilitySize(t,b)||workspace.Length!=3*n||
                x.Overlaps(y)||x.Overlaps(workspace)||ff.Overlaps(y)||ff.Overlaps(workspace)||p.Overlaps(y)||p.Overlaps(workspace)||workspace.Overlaps(y)||
                (first&&(x.Overlaps(p)||ff.Overlaps(p)))||mask.Overlaps(MemoryMarshal.AsBytes(y))||mask.Overlaps(MemoryMarshal.AsBytes(workspace))||mask.Overlaps(MemoryMarshal.AsBytes(p)))
                throw new ArgumentException("Stage0 layer shape/alias.");
            foreach(byte v in mask)if(v>1)throw new ArgumentException("Stage0 binary mask.");
            foreach(float v in x)if(!float.IsFinite(v))throw new ArgumentException("Stage0 finite input.");
            foreach(float v in ff)if(!float.IsFinite(v))throw new ArgumentException("Stage0 finite boundary.");
        }
        private static void CheckBackend(PeelDotBackend b){if(b!=PeelDotBackend.Automatic&&b!=PeelDotBackend.Scalar&&b!=PeelDotBackend.Avx2)throw new ArgumentOutOfRangeException(nameof(b));}
        internal void RunFirst(ReadOnlySpan<float>x,ReadOnlySpan<float>ff,ReadOnlySpan<byte>mask,int t,int b,
            Span<float>prob,Span<float>workspace,Span<float>y,PeelDotBackend backend=PeelDotBackend.Automatic)
        {
            Validate(x,ff,mask,t,b,prob,workspace,y,true);CheckBackend(backend);
            int rows=RowCount(t,b),n=rows*m.Width,nq=rows*m.Query.PackedWidth,npos=(2*t-1)*m.Position.OutputWidth;
            var temp=workspace.Slice(0,n);var w=workspace.Slice(n,2*n);
            const PeelAttentionDotProfile ap=PeelAttentionDotProfile.LegacySaturatingPairs;
            const PeelDotProfile cp=PeelDotProfile.LegacySaturatingPairs;
            var qkp=w.Slice(0,nq);var pos=w.Slice(nq,npos);
            m.Query.Run(x,rows,qkp,ap);m.Position.Run(t,pos,ap);PeelMlasReferenceAttention.Compute(qkp,pos,mask,t,b,m.HeadCount,prob);
            PeelMlasReferenceNonlinearMix.Run(m.Nonlinear,ff,prob,t,b,w.Slice(0,PeelNonlinearAttention.Workspace(t,b,m.Width)),y);
            m.Standard1.Run(y,prob,t,b,w.Slice(0,PeelStandardAttention.Workspace(t,b,m.Width)),temp,ap);
            c1.Run(temp,mask,t,b,y,w,cp,backend);
        }
        internal void RunSecond(ReadOnlySpan<float>mid,ReadOnlySpan<byte>mask,int t,int b,ReadOnlySpan<float>prob,
            Span<float>workspace,Span<float>y,PeelDotBackend backend=PeelDotBackend.Automatic)
        {
            Validate(mid,mid,mask,t,b,prob,workspace,y,false);CheckBackend(backend);
            int n=RowCount(t,b)*m.Width;var temp=workspace.Slice(0,n);var w=workspace.Slice(n,2*n);
            m.Standard2.Run(mid,prob,t,b,w.Slice(0,PeelStandardAttention.Workspace(t,b,m.Width)),temp,PeelAttentionDotProfile.LegacySaturatingPairs);
            c2.Run(temp,mask,t,b,y,w,PeelDotProfile.LegacySaturatingPairs,backend);
        }
    }
}

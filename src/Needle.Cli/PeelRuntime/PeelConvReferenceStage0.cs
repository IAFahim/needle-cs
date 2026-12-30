using System;
using System.Runtime.InteropServices;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelConvReferenceStage0
{
    internal const int C=192;
    internal readonly int Width;
    private readonly PeelConvAffine input,output;
    private readonly PeelDepthwise depth;
    internal int TensorPayload=>input.TensorBytes+output.TensorBytes+depth.TensorBytes;
    internal int SumPayload=>input.SumBytes+output.SumBytes;
    private readonly int residualNode;
    private PeelConvReferenceStage0(int width,int kernel,PeelConvAffine input,PeelConvAffine output,PeelDepthwise depth,int inNode,int outNode,int depNode,int residual)
    {
        if((width!=192&&width!=256&&width!=384&&width!=512)||(kernel!=(width>=384?15:31))||input.Node!=inNode||input.Input!=width||input.Output!=2*width||output.Node!=outNode||output.Input!=width||output.Output!=width||
           depth.Node!=depNode||depth.Channels!=width||depth.Kernel!=kernel)throw new ArgumentException("Unexpected pinned convolution identities.");
        Width=width;this.input=input;this.output=output;this.depth=depth;residualNode=residual;
    }
    internal static PeelConvReferenceStage0 LoadBranch(string affineOriginal,string affineAdditional,string depthDir,int layer,int branch)
    {
        (int width,int kernel,int i,int o,int d,int r)=(layer,branch) switch {(0,0)=>(192,31,238,265,254,267),(0,1)=>(192,31,306,333,322,335),(1,0)=>(192,31,491,518,507,520),(1,1)=>(192,31,559,586,575,588),(2,0)=>(256,31,786,813,802,815),(2,1)=>(256,31,854,881,870,883),(3,0)=>(256,31,1039,1066,1055,1068),(3,1)=>(256,31,1107,1134,1123,1136),(4,0)=>(384,15,1355,1382,1371,1384),(4,1)=>(384,15,1423,1450,1439,1452),(5,0)=>(384,15,1608,1635,1624,1637),(5,1)=>(384,15,1676,1703,1692,1705),(6,0)=>(384,15,1861,1888,1877,1890),(6,1)=>(384,15,1929,1956,1945,1958),(7,0)=>(512,15,2177,2204,2193,2206),(7,1)=>(512,15,2245,2272,2261,2274),(8,0)=>(512,15,2430,2457,2446,2459),(8,1)=>(512,15,2498,2525,2514,2527),(9,0)=>(512,15,2683,2710,2699,2712),(9,1)=>(512,15,2751,2778,2767,2780),(10,0)=>(512,15,2936,2963,2952,2965),(10,1)=>(512,15,3004,3031,3020,3033),(11,0)=>(384,15,3239,3266,3255,3268),(11,1)=>(384,15,3307,3334,3323,3336),(12,0)=>(384,15,3492,3519,3508,3521),(12,1)=>(384,15,3560,3587,3576,3589),(13,0)=>(384,15,3745,3772,3761,3774),(13,1)=>(384,15,3813,3840,3829,3842),(14,0)=>(256,31,4048,4075,4064,4077),(14,1)=>(256,31,4116,4143,4132,4145),(15,0)=>(256,31,4301,4328,4317,4330),(15,1)=>(256,31,4369,4396,4385,4398),_=>throw new ArgumentOutOfRangeException(nameof(layer))};
        return new(width,kernel,PeelConvAffine.LoadAll(affineOriginal,affineAdditional,i),PeelConvAffine.LoadAll(affineOriginal,affineAdditional,o),PeelDepthwise.Load(depthDir,d),i,o,d,r);
    }
    internal static int Rows(int t,int b)
    {
        if(t<1||b<1||checked(t*b)>PeelConvAffine.MaxRows)throw new ArgumentOutOfRangeException(nameof(t));
        return t*b;
    }
    internal static int Workspace(int t,int b,int width=C)
    {if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));return checked(2*Rows(t,b)*width);}
    internal sealed class Diagnostics
    {
        internal readonly int Rows,Width;
        internal readonly byte[] Q1,Q2;
        internal readonly float[] InRaw,InBias,Glu,Depth,Activation,OutRaw,OutBias;
        internal Diagnostics(int rows,int width=C)
        {
            if(width!=192&&width!=256&&width!=384&&width!=512)throw new ArgumentOutOfRangeException(nameof(width));Rows=rows;Width=width;int n=rows*width;Q1=new byte[n];Q2=new byte[n];InRaw=new float[2*n];InBias=new float[2*n];
            Glu=new float[n];Depth=new float[n];Activation=new float[n];OutRaw=new float[n];OutBias=new float[n];
        }
        internal bool Aliases(ReadOnlySpan<float>x)=>x.Overlaps(InRaw)||x.Overlaps(InBias)||x.Overlaps(Glu)||x.Overlaps(Depth)||
            x.Overlaps(Activation)||x.Overlaps(OutRaw)||x.Overlaps(OutBias)||MemoryMarshal.AsBytes(x).Overlaps(Q1)||MemoryMarshal.AsBytes(x).Overlaps(Q2);
        internal bool Aliases(ReadOnlySpan<byte>x)=>x.Overlaps(Q1)||x.Overlaps(Q2)||x.Overlaps(MemoryMarshal.AsBytes(InRaw.AsSpan()))||
            x.Overlaps(MemoryMarshal.AsBytes(InBias.AsSpan()))||x.Overlaps(MemoryMarshal.AsBytes(Glu.AsSpan()))||
            x.Overlaps(MemoryMarshal.AsBytes(Depth.AsSpan()))||x.Overlaps(MemoryMarshal.AsBytes(Activation.AsSpan()))||
            x.Overlaps(MemoryMarshal.AsBytes(OutRaw.AsSpan()))||x.Overlaps(MemoryMarshal.AsBytes(OutBias.AsSpan()));
    }
    internal sealed class Session
    {
        private readonly PeelConvAffine.Session input,output;
        private readonly PeelDepthwise depth;
        private readonly int residualNode,Width;
        internal int ScratchPayload=>input.ScratchPayloadBytes+output.ScratchPayloadBytes;
        internal Session(PeelConvReferenceStage0 model)
        {ArgumentNullException.ThrowIfNull(model);input=new(model.input);output=new(model.output);depth=model.depth;residualNode=model.residualNode;Width=model.Width;}
        internal (float S1,int Z1,float S2,int Z2) Run(ReadOnlySpan<float>x,ReadOnlySpan<byte> invalid,
            int t,int b,Span<float>y,Span<float>work,PeelDotProfile profile,PeelDotBackend backend=PeelDotBackend.Automatic,
            bool vector=true,Diagnostics? d=null)
        {
            int rows=Rows(t,b),n=rows*Width;
            if(x.Length!=n||y.Length!=n||work.Length!=2*n||invalid.Length!=rows||
               x.Overlaps(y)||x.Overlaps(work)||y.Overlaps(work)||invalid.Overlaps(MemoryMarshal.AsBytes(x))||
               invalid.Overlaps(MemoryMarshal.AsBytes(y))||invalid.Overlaps(MemoryMarshal.AsBytes(work))||
               (d!=null&&(d.Rows!=rows||d.Width!=Width||d.Aliases(x)||d.Aliases(y)||d.Aliases(work)||d.Aliases(invalid))))
                throw new ArgumentException("Conv1 shape/alias.");
            foreach(byte v in invalid)if(v>1)throw new ArgumentException("Mask must be binary.");
            if(profile!=PeelDotProfile.LegacySaturatingPairs)throw new ArgumentException("Exact compatibility requires pinned legacy integer profile.");
            var a=input.Run(x,work,rows,profile,backend,d==null?default:d.Q1,d==null?default:d.InRaw);
            if(d!=null)work.CopyTo(d.InBias);
            var g=PeelMlasReferenceConv.GluInPlace(work,rows,Width);if(d!=null)g.CopyTo(d.Glu);
            var tail=work.Slice(n,n);depth.RunReferenceBatch(g,invalid,t,b,tail);if(d!=null)tail.CopyTo(d.Depth);
            PeelMlasReferenceConv.SwooshInPlace(tail,rows,Width);if(d!=null)tail.CopyTo(d.Activation);
            var o=output.Run(tail,y,rows,profile,backend,d==null?default:d.Q2,d==null?default:d.OutRaw);
            if(d!=null)y.CopyTo(d.OutBias);
            PeelConvSwooshR.AddResidualInPlace(residualNode,x,y,rows,vector);
            return(a.Scale,a.Zero,o.Scale,o.Zero);
        }
    }
}

using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;
using Needle.Peel.Native;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelMidpointBypass
{
    internal const int MaxRows=1496;
    internal readonly int Node,Width;
    private readonly float[] scale;
    internal int ParameterBytes=>sizeof(float)*scale.Length;
    internal const int ScratchBytes=0;
    private PeelMidpointBypass(int node,int width,float[] scale)
    {
        if(scale.Length!=width)throw new InvalidDataException("Unexpected midpoint scale width.");
        foreach(float v in scale)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite midpoint scale.");
        Node=node;Width=width;this.scale=scale;
    }
    internal static PeelMidpointBypass Load(string directory,int node)
    {
        (int C,string Hash) id=node switch
        {
            282=>(192,"be58a6c8430e0bc88e23e21d87527dbae3c383565c64712d9e258d99b0240505"),
            535=>(192,"15e29baa949f9d8d39208d046c8d68592b2af94544875d6722318fcc9affb5f6"),
            830=>(256,"40ce819b0a05eb3add285fd6b7710899f569aeddbc05a6cffab5d92ec2cd09c4"),
            1083=>(256,"9e1ce83a9ddea12c24467902c44ca9819444b757792ce0ebd10da877a8b0e850"),
            1399=>(384,"f72c14cf52abd6ee352519737071394bffa6485afcadbb18300be5efaf9cae3a"),
            1652=>(384,"8a22ad4ec88c1240bf27d2f6d47e3d7c698e23a3cff9248f0a318638e85f8dbd"),
            1905=>(384,"bcb68a6d8d6356c4c33d5fc3a6f8053c26dbe69f131af89a902b187b3fc1c92b"),
            2221=>(512,"b9d3f6468c8967c63a78b25f2e83b3bd5e4bb0e5f8e5458f823d8ac779459327"),
            2474=>(512,"3a78150c064d46eb37ec2f12cc47224e4b6d8de34733b307cd66f723716070c8"),
            2727=>(512,"1f32c5620cf18144341b10880340ce321729a0314ae43cd0fa673b17606ab3bc"),
            2980=>(512,"d1c2c1833d70538a3ea471c310a477b8e0e280c4fa1097c1afe546f4cc70c170"),
            3283=>(384,"ec91307f2d65ef708429271747014d5451584e6da593d48c304263b18a6eff34"),
            3536=>(384,"a4684f5bf7ba3f165fb62703e19fa1b3e8b5b9ee1d68b9418cfed06b61175ab4"),
            3789=>(384,"00dc3724d070c0c70e18201d8219ff989cc5c77b67fc40fd2b1adcf6dd8d2409"),
            4092=>(256,"43583071120fb565f8caed7fef4bc8b9900be7b6803b495777e8a6f929f8b4d6"),
            4345=>(256,"848baceedb61cbdff8bfc50e6b837a13c2016e1834e555bdd4ecb50a9a3cbc26"),
            _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown pinned midpoint Sub node.")
        };
        string filename=node.ToString(System.Globalization.CultureInfo.InvariantCulture)+"-scale.f32";
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,filename));
        if(raw.Length!=id.C*4||!Convert.ToHexString(SHA256.HashData(raw)).Equals(id.Hash,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned midpoint scale identity.");
        var scale=new float[id.C];
        for(int i=0;i<scale.Length;++i)
            scale[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return new PeelMidpointBypass(node,id.C,scale);
    }
    private void Validate(ReadOnlySpan<float> processed,ReadOnlySpan<float> original,int rows)
    {
        if(rows<1||rows>MaxRows||processed.Length!=rows*Width||original.Length!=processed.Length||processed.Overlaps(original))
            throw new ArgumentException("Unexpected midpoint shapes or nonseparate original/processed ownership.");
        foreach(float v in processed)if(!float.IsFinite(v))throw new ArgumentException("Midpoint processed must be finite.");
        foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Midpoint original must be finite.");
    }
    internal void Run(ReadOnlySpan<float> processed,ReadOnlySpan<float> original,int rows,Span<float> destination)
    {
        Validate(processed,original,rows);
        if(destination.Length!=processed.Length||processed.Overlaps(destination)||original.Overlaps(destination))
            throw new ArgumentException("Unexpected or aliased midpoint destination.");
        PeelBiasNorm.Bypass(processed,original,scale,destination);
    }
    internal void RunInPlace(ReadOnlySpan<float> original,Span<float> processed,int rows)
    {
        Validate(processed,original,rows);
        PeelBiasNorm.Bypass(processed,original,scale,processed);
    }
}

internal sealed partial class PeelFirstFf2Midpoint
{
    internal const int Width=192,Hidden=512;
    private readonly PeelFeedForward ff;
    private readonly PeelMidpointBypass bypass;
    private PeelFirstFf2Midpoint(PeelFeedForward ff,PeelMidpointBypass bypass)
    {
        if(ff.Width!=Width||ff.Hidden!=Hidden||bypass.Node!=282||bypass.Width!=Width)
            throw new ArgumentException("Unexpected first FF2/midpoint identities.");
        this.ff=ff;this.bypass=bypass;
    }
    internal static PeelFirstFf2Midpoint Load(string ffDirectory,string midDirectory)=>
        new(PeelFeedForward.LoadPinned(ffDirectory,268),PeelMidpointBypass.Load(midDirectory,282));
    internal int OptionalWorkspaceElements(int rows)=>ff.WorkspaceElements(rows);
    internal sealed class Diagnostics
    {
        internal readonly int Rows;
        internal readonly PeelFeedForward.Diagnostics Ff;
        internal readonly float[] AfterFf;
        internal Diagnostics(PeelFirstFf2Midpoint model,int rows)
        {
            Ff=new PeelFeedForward.Diagnostics(model.ff,rows);
            Rows=rows;AfterFf=new float[rows*Width];
        }
        internal bool Aliases(ReadOnlySpan<float> v)=>v.Overlaps(AfterFf)||Ff.Aliases(v);
    }
    internal sealed class Session
    {
        private readonly PeelFeedForward.Session ff;
        private readonly PeelMidpointBypass bypass;
        internal int ScratchPayloadBytes=>ff.ScratchPayloadBytes;
        internal Session(PeelFirstFf2Midpoint model,PeelFfMath math=PeelFfMath.Portable)
        {
            ArgumentNullException.ThrowIfNull(model);
            ff=new PeelFeedForward.Session(model.ff,math);bypass=model.bypass;
        }
        internal (float Scale1,int Zero1,float Scale2,int Zero2) Run(
            ReadOnlySpan<float> x,ReadOnlySpan<float> original,Span<float> y,int rows,
            PeelDotProfile profile,Span<float> cachedHidden=default,Diagnostics? diagnostic=null)
        {
            if(rows<1||rows>PeelFeedForward.MaxRows||x.Length!=rows*Width||original.Length!=x.Length||y.Length!=x.Length||
                x.Overlaps(original)||x.Overlaps(y)||original.Overlaps(y))
                throw new ArgumentException("Unexpected FF2/midpoint shapes or aliases.");
            if(!cachedHidden.IsEmpty&&(cachedHidden.Length!=rows*Hidden||x.Overlaps(cachedHidden)||
                original.Overlaps(cachedHidden)||y.Overlaps(cachedHidden)))
                throw new ArgumentException("Unexpected or aliased optional FF2 cache.");
            if(diagnostic!=null&&(diagnostic.Rows!=rows||diagnostic.Aliases(x)||diagnostic.Aliases(original)||
                diagnostic.Aliases(y)||diagnostic.Aliases(cachedHidden)))
                throw new ArgumentException("Unexpected or aliased FF2/midpoint diagnostics.");
            foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Original block input must be finite.");
            var p=ff.Run(x,y,rows,profile,cachedHidden,diagnostic?.Ff);
            if(diagnostic!=null)y.CopyTo(diagnostic.AfterFf);
            bypass.RunInPlace(original,y,rows);
            return p;
        }
    }
}

using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;
using Needle.Peel.Native;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelFirstTerminalNorm
{
    internal const int Width=192;
    private readonly float[] bias,bypass;
    private readonly float scale;
    internal const int ParameterBytes=(2*Width+1)*sizeof(float);
    internal const int ScratchBytes=0;
    private PeelFirstTerminalNorm(float[] bias,float scale,float[] bypass)
    {
        if(bias.Length!=Width||bypass.Length!=Width||!float.IsFinite(scale)||scale<=0f)
            throw new InvalidDataException("Unexpected first terminal norm parameters.");
        foreach(float v in bias)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite norm bias.");
        foreach(float v in bypass)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite terminal bypass scale.");
        this.bias=bias;this.scale=scale;this.bypass=bypass;
    }
    internal static PeelFirstTerminalNorm Load(string directory)
    {
        float[] b=Read(directory,"norm-bias.f32",Width,"ce4bb470d43e03f8206c461dc5dbee59a5ee25538e87f2d7925cbe6c740b0438");
        float[] s=Read(directory,"norm-scale.f32",1,"6856c2a71da26d6f402fc469ac6f4c1fb36b28ab39d7dafbb87b96930c6df890");
        float[] bs=Read(directory,"terminal-scale.f32",Width,"a24f38a765ffa8c181de28f32e7a5815650ff3f94e1688c24c935e7f77758cd2");
        return new PeelFirstTerminalNorm(b,s[0],bs);
    }
    private static float[] Read(string directory,string name,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,name));
        if(raw.Length!=count*4||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected terminal parameter identity "+name);
        var x=new float[count];
        for(int i=0;i<x.Length;++i)x[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return x;
    }
    internal void RunInPlace(ReadOnlySpan<float> original,Span<float> processed,int rows,Span<float> normalized=default,PeelFfMath math=PeelFfMath.Portable)
    {
        if(rows<1||rows>PeelFeedForward.MaxRows||processed.Length!=rows*Width||original.Length!=processed.Length||
            original.Overlaps(processed))
            throw new ArgumentException("Unexpected first terminal shape/ownership.");
        if(!normalized.IsEmpty&&(normalized.Length!=processed.Length||original.Overlaps(normalized)||processed.Overlaps(normalized)))
            throw new ArgumentException("Unexpected or aliased normalized diagnostic.");
        foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Original block input must be finite.");
        foreach(float v in processed)if(!float.IsFinite(v))throw new ArgumentException("FF3 residual must be finite.");
        if(!normalized.IsEmpty)PeelBiasNorm.Normalize(processed,bias,scale,normalized,math==PeelFfMath.OrtCpu1232X64);
        PeelBiasNorm.NormalizeAndBypass(processed,original,bias,scale,bypass,processed,math==PeelFfMath.OrtCpu1232X64);
    }
}

internal sealed partial class PeelFirstFf3Terminal
{
    internal const int Width=192,Hidden=640;
    private readonly PeelFeedForward ff;
    private readonly PeelFirstTerminalNorm terminal;
    private PeelFirstFf3Terminal(PeelFeedForward ff,PeelFirstTerminalNorm terminal)
    {
        if(ff.Width!=Width||ff.Hidden!=Hidden)throw new ArgumentException("Unexpected first FF3 shape.");
        this.ff=ff;this.terminal=terminal;
    }
    internal static PeelFirstFf3Terminal Load(string ffDir,string normDir)=>
        new(PeelFeedForward.LoadPinned(ffDir,336),PeelFirstTerminalNorm.Load(normDir));
    internal int OptionalWorkspaceElements(int rows)=>ff.WorkspaceElements(rows);
    internal sealed class Diagnostics
    {
        internal readonly int Rows;
        internal readonly PeelFeedForward.Diagnostics Ff;
        internal readonly float[] AfterFf,Normalized;
        internal Diagnostics(PeelFirstFf3Terminal model,int rows)
        {
            Ff=new PeelFeedForward.Diagnostics(model.ff,rows);Rows=rows;
            AfterFf=new float[rows*Width];Normalized=new float[rows*Width];
        }
        internal bool Aliases(ReadOnlySpan<float> v)=>v.Overlaps(AfterFf)||v.Overlaps(Normalized)||Ff.Aliases(v);
    }
    internal sealed class Session
    {
        private readonly PeelFeedForward.Session ff;
        private readonly PeelFirstTerminalNorm terminal;
        private readonly PeelFfMath math;
        internal int ScratchPayloadBytes=>ff.ScratchPayloadBytes;
        internal Session(PeelFirstFf3Terminal model,PeelFfMath math=PeelFfMath.Portable)
        {
            ArgumentNullException.ThrowIfNull(model);
            ff=new PeelFeedForward.Session(model.ff,math);terminal=model.terminal;this.math=math;
        }
        internal (float Scale1,int Zero1,float Scale2,int Zero2) Run(
            ReadOnlySpan<float> x,ReadOnlySpan<float> original,Span<float> y,int rows,
            PeelDotProfile profile,Span<float> cachedHidden=default,Diagnostics? diagnostic=null)
        {
            if(rows<1||rows>PeelFeedForward.MaxRows||x.Length!=rows*Width||original.Length!=x.Length||y.Length!=x.Length||
                x.Overlaps(original)||x.Overlaps(y)||original.Overlaps(y))
                throw new ArgumentException("Unexpected FF3/terminal shapes or aliases.");
            if(!cachedHidden.IsEmpty&&(cachedHidden.Length!=rows*Hidden||x.Overlaps(cachedHidden)||
                original.Overlaps(cachedHidden)||y.Overlaps(cachedHidden)))
                throw new ArgumentException("Unexpected or aliased FF3 cache.");
            if(diagnostic!=null&&(diagnostic.Rows!=rows||diagnostic.Aliases(x)||diagnostic.Aliases(original)||
                diagnostic.Aliases(y)||diagnostic.Aliases(cachedHidden)))
                throw new ArgumentException("Unexpected or aliased FF3/terminal diagnostics.");
            foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Original block input must be finite.");
            var p=ff.Run(x,y,rows,profile,cachedHidden,diagnostic?.Ff);
            Span<float> normal=diagnostic==null?default:diagnostic.Normalized.AsSpan();
            if(diagnostic!=null)y.CopyTo(diagnostic.AfterFf);
            terminal.RunInPlace(original,y,rows,normal,math);
            return p;
        }
    }
}

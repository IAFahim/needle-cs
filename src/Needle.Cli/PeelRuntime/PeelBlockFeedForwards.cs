using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;
using Needle.Peel.Native;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelBlockTerminalNorm
{
    internal int Node { get; }
    internal int Width { get; }
    internal int ParameterBytes => (bias.Length+bypass.Length+1)*sizeof(float);
    private readonly float[] bias,bypass;
    private readonly float scale;
    private PeelBlockTerminalNorm(int node,int width,float[] bias,float scale,float[] bypass)
    {
        if(bias.Length!=width||bypass.Length!=width||!float.IsFinite(scale)||scale<=0f)
            throw new InvalidDataException("Unexpected terminal parameters.");
        foreach(float v in bias)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite terminal bias.");
        foreach(float v in bypass)if(!float.IsFinite(v))throw new InvalidDataException("Nonfinite terminal bypass.");
        Node=node;Width=width;this.bias=bias;this.scale=scale;this.bypass=bypass;
    }
    internal static PeelBlockTerminalNorm Load(string directory,int node)
    {
        (int C,string bh,string sh,string yh)=node switch {
            603 => (192,"e93352f2251ef6f0c7f21705dc84ca7a0c9b95545d4f70c144df5f9b2831eb1f","8b1943a3fc8fca474802a9d0976f5fbda2c46c1b0b25915a846d0afe52f08673","2fd664e6d886b4b9cf83a83cbfaef83e8750dd42cdbb34c6c6f69f7e937d0095"),
            898 => (256,"ab6e2f2da4d0df69803be61ac886ac28b2b18e4d49fbe342dfa64630da8a38a4","acafbf5c0f2f0712624e521698bcfe11b0b943a25e56afec86ab642c261bc7b0","ce3d0660f106f1d7f9a492ff6f3ca9a416e00cbf3ab9bac2252841fb37dc503d"),
            1151 => (256,"3dc90cf85f155593eb6603ff6a0f9383cd1ba9f95891b4611a31cd8aaeebb25c","7806f153a4b5f14f37f338e1a810219ecda0c7d99025c85aacc975136211e543","3993ade6f1d33920f5f74b7222623fe893579a66205581ac09b408e23d1453ff"),
            1467 => (384,"93b2dad0b37a413054055a089678ff5fe1cfc03d1d8f67e60f469710208c7aad","9439b66d6abeafe81734cc87bae8fc41968acba34e065d2469df31a7e2b8253b","fe2a8909d307bcc0dfd40a9c2ac1e3b3364040e6298bd17796edd30da7d72b78"),
            1720 => (384,"456620f885cf0ec43e173e9ea2ce28b1fe9032b9a11f236a88bd1576b3248f99","104c9e7162c15cd6c187095f2676c7171491883e3a1c9f43194d199d11a9cb96","e5041627889ab3b89a4d3bfe97dd1b315092ca6cde2a0838036c5cf2092fcc92"),
            1973 => (384,"3e51c67bff3d5a2b1251052e1ab38adc4244a79ee41e5079719201e6cc18812d","8c46ac62814cd04fb54258cc163aea1ae5cb054d9755c4bc7767d8dcb0a61bcb","a8229590465869e701b74a4fd9d691b9f3c474acbd78b6a0b967bfa0a35f34c9"),
            2289 => (512,"04dbdb2dcd83402362e7a292597d6367b017b2ac4039aed7068b503d3bd56bce","17b16f53fad89413c610349f8d8d2e4fc533b7274771d4030cd941db1daecbec","961de1a4acd3940edb1cf8bfdf0a570b489ef3bef998e9e3c7fb52e9d72a1c9d"),
            2542 => (512,"d4a459daee5f89056c1e3c25b6db31eee02fdabe27c1ccffaae96761c142832f","170fe5060c8686d28720f848313528e54cb2c4a02f4435df273a1a43e09da000","3b7584da056c7d565625fad6318c30bb499d3ce18973d6d0fae93c5d9c8fa354"),
            2795 => (512,"dac9a10724cfe0af558ca4d3797a18f395cd55fbfb25010f551eabd38534401a","ad16645c2102b4827394422303b4ad8180378ba3aa9192db3ab0087aa79054b2","cb0bdd24331281e857bd289db536b98460c6e557acc582c5f75f7edec266f60f"),
            3048 => (512,"713f4002ef1c893383b8f66311060786f968bcc75c843fc534c2349f71701ac7","91cc6602c1908f8aa96c677ddabd504f8b2331beb2dccbdd56fcddbff0556fe6","26e7719ef310e6b0f6fbe216fce0dd2d0beb27e7c137bb7476b43ed1f942dfe9"),
            3351 => (384,"522b1ce7af90311b1ddf2a63dbdf9d476e69d5584d7b3f78b7943ef291e68bec","d25d306af36800ae47663750dc21e611884c5d923be20e2541f1ab97551ff64e","ea7b499fc7d0ababa93bf5038bb4997a9b4b1ae237235f549e0e964038123c07"),
            3604 => (384,"cd7719bc6425f8cd91f60a2580b672d3534266c9db99a6182b9f2664899a3da0","a1a50bbf9f248018007175dccb59964c1e0b9bfda13bd2931d8d53bc89f22f9c","037b66aa7304c3b9833315ef6d8f15347a2522e962403817fccb9602b6023c5e"),
            3857 => (384,"f768266c0c6244e0bdf470622e25b22acb8ab4ab7d131b6cda3ac3447d69e269","3df7ddb9a5ea9538c59c2a56ab0268b363f83cf59661d5381b91586c5178d223","fb6ed18e846e4bd960b99063b7f3c71442e8e714585d76ccb23af7ff4ff63117"),
            4160 => (256,"f3737dc78a3242892f34263f39ac3de9ee8d6bd9101f14175aaf861bf9fc18a0","f126963c42cb72234dc83e26c79538e09c7b6c8a1be3885954a85f2f2af9d93c","e360ce6805d826c0192b2dc0202a9d7c87c7593805f2dbb9b7b44a1f183aeac7"),
            4413 => (256,"1cd06a7db7d2688adbfa3bb98b56bac1a6ff5db0750c0e254c25009ebd9bb64e","c21a181c97ba79a06e41f3f57ee3502570ff181a8e6140c9e5565c003b2b889b","a2330c1788a8350490483d2557d1e18b198b360a48cb54a040f8e87170b41eaa"),
            _ => throw new ArgumentOutOfRangeException(nameof(node),"Unknown pinned terminal Sub node.")
        };
        string p=node.ToString(System.Globalization.CultureInfo.InvariantCulture)+"-";
        return new PeelBlockTerminalNorm(node,C,Read(directory,p+"bias.f32",C,bh),
            Read(directory,p+"scale.f32",1,sh)[0],Read(directory,p+"bypass.f32",C,yh));
    }
    private static float[] Read(string dir,string name,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(dir,name));
        if(raw.Length!=checked(count*4)||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected terminal tensor identity: "+name);
        var a=new float[count];
        for(int i=0;i<count;++i)a[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return a;
    }
    internal void RunInPlace(ReadOnlySpan<float> original,Span<float> processed,int rows,Span<float> normalized=default,PeelFfMath math=PeelFfMath.Portable)
    {
        if(rows<1||rows>PeelFeedForward.MaxRows||original.Length!=rows*Width||
            processed.Length!=original.Length||original.Overlaps(processed))
            throw new ArgumentException("Unexpected terminal shape/ownership.");
        if(!normalized.IsEmpty&&(normalized.Length!=processed.Length||original.Overlaps(normalized)||processed.Overlaps(normalized)))
            throw new ArgumentException("Aliased terminal diagnostic.");
        foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Nonfinite original block input.");
        foreach(float v in processed)if(!float.IsFinite(v))throw new ArgumentException("Nonfinite terminal input.");
        if(!normalized.IsEmpty)PeelBiasNorm.Normalize(processed,bias,scale,normalized,math==PeelFfMath.OrtCpu1232X64);
        PeelBiasNorm.NormalizeAndBypass(processed,original,bias,scale,bypass,processed,math==PeelFfMath.OrtCpu1232X64);
    }
}

internal sealed partial class PeelBlockFeedForwards
{
    internal int BlockStart { get; }
    internal int Width { get; }
    internal int OriginalNode => BlockStart-1;
    internal int ParameterPayloadBytes => f1.TensorBytes+f2.TensorBytes+f3.TensorBytes+
        f1.SumBytes+f2.SumBytes+f3.SumBytes+midpoint.ParameterBytes+terminal.ParameterBytes;
    private readonly PeelFeedForward f1,f2,f3;
    private readonly PeelMidpointBypass midpoint;
    private readonly PeelBlockTerminalNorm terminal;
    private PeelBlockFeedForwards(int blockStart,PeelFeedForward f1,PeelFeedForward f2,PeelFeedForward f3,
        PeelMidpointBypass midpoint,PeelBlockTerminalNorm terminal)
    {
        if(f1.Width!=f2.Width||f1.Width!=f3.Width||f1.Width!=midpoint.Width||f1.Width!=terminal.Width)
            throw new InvalidDataException("Inconsistent block FF widths.");
        BlockStart=blockStart;Width=f1.Width;this.f1=f1;this.f2=f2;this.f3=f3;this.midpoint=midpoint;this.terminal=terminal;
    }
    internal static PeelBlockFeedForwards Load(string ffDirectory,string midpointDirectory,string terminalDirectory,int blockStart)
    {
        (int C,int h1,int h2,int h3,int n1,int n2,int n3,int mn,int tn)=blockStart switch {
            359 => (192,384,512,640,360,521,589,535,603),
            640 => (256,576,768,960,641,816,884,830,898),
            907 => (256,576,768,960,908,1069,1137,1083,1151),
            1210 => (384,768,1024,1280,1211,1385,1453,1399,1467),
            1476 => (384,768,1024,1280,1477,1638,1706,1652,1720),
            1729 => (384,768,1024,1280,1730,1891,1959,1905,1973),
            2032 => (512,1152,1536,1920,2033,2207,2275,2221,2289),
            2298 => (512,1152,1536,1920,2299,2460,2528,2474,2542),
            2551 => (512,1152,1536,1920,2552,2713,2781,2727,2795),
            2804 => (512,1152,1536,1920,2805,2966,3034,2980,3048),
            3097 => (384,768,1024,1280,3098,3269,3337,3283,3351),
            3360 => (384,768,1024,1280,3361,3522,3590,3536,3604),
            3613 => (384,768,1024,1280,3614,3775,3843,3789,3857),
            3906 => (256,576,768,960,3907,4078,4146,4092,4160),
            4169 => (256,576,768,960,4170,4331,4399,4345,4413),
            _ => throw new ArgumentOutOfRangeException(nameof(blockStart),"Unknown authenticated block start.")
        };
        var f1=PeelFeedForward.LoadPinned(ffDirectory,n1);var f2=PeelFeedForward.LoadPinned(ffDirectory,n2);var f3=PeelFeedForward.LoadPinned(ffDirectory,n3);
        if(f1.Width!=C||f2.Width!=C||f3.Width!=C||f1.Hidden!=h1||f2.Hidden!=h2||f3.Hidden!=h3)
            throw new InvalidDataException("Unexpected pinned block FF shapes.");
        return new PeelBlockFeedForwards(blockStart,f1,f2,f3,PeelMidpointBypass.Load(midpointDirectory,mn),PeelBlockTerminalNorm.Load(terminalDirectory,tn));
    }
    private PeelFeedForward Model(int segment)=>segment switch {1=>f1,2=>f2,3=>f3,_=>throw new ArgumentOutOfRangeException(nameof(segment))};
    internal int Hidden(int segment)=>Model(segment).Hidden;
    internal int OptionalWorkspaceElements(int segment,int rows)=>Model(segment).WorkspaceElements(rows);
    internal sealed class Diagnostics
    {
        internal readonly int Segment,Rows;
        internal readonly PeelFeedForward.Diagnostics Ff;
        internal readonly float[] AfterFf,Normalized;
        internal Diagnostics(PeelBlockFeedForwards m,int segment,int rows)
        {
            Ff=new PeelFeedForward.Diagnostics(m.Model(segment),rows);Segment=segment;Rows=rows;
            AfterFf=new float[checked(rows*m.Width)];Normalized=segment==3?new float[AfterFf.Length]:Array.Empty<float>();
        }
        internal bool Aliases(ReadOnlySpan<float> v)=>v.Overlaps(AfterFf)||v.Overlaps(Normalized)||Ff.Aliases(v);
    }
    internal sealed class Session
    {
        private readonly PeelBlockFeedForwards model;
        private readonly PeelFeedForward.Session a,b,c;
        private readonly PeelFfMath math;
        internal int ScratchPayloadBytes=>a.ScratchPayloadBytes+b.ScratchPayloadBytes+c.ScratchPayloadBytes;
        internal Session(PeelBlockFeedForwards model,PeelFfMath math=PeelFfMath.Portable)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));
            a=new PeelFeedForward.Session(model.f1,math);b=new PeelFeedForward.Session(model.f2,math);c=new PeelFeedForward.Session(model.f3,math);this.math=math;
        }
        internal (float Scale1,int Zero1,float Scale2,int Zero2) RunFf1(
            ReadOnlySpan<float> original,Span<float> output,int rows,PeelDotProfile profile,Span<float> cache=default,Diagnostics? diagnostic=null)
            =>Run(1,original,original,output,rows,profile,cache,diagnostic);
        internal (float Scale1,int Zero1,float Scale2,int Zero2) RunFf2Midpoint(
            ReadOnlySpan<float> conv1,ReadOnlySpan<float> original,Span<float> output,int rows,PeelDotProfile profile,Span<float> cache=default,Diagnostics? diagnostic=null)
            =>Run(2,conv1,original,output,rows,profile,cache,diagnostic);
        internal (float Scale1,int Zero1,float Scale2,int Zero2) RunFf3Terminal(
            ReadOnlySpan<float> conv2,ReadOnlySpan<float> original,Span<float> output,int rows,PeelDotProfile profile,Span<float> cache=default,Diagnostics? diagnostic=null)
            =>Run(3,conv2,original,output,rows,profile,cache,diagnostic);
        internal (float Scale1,int Zero1,float Scale2,int Zero2) Run(
            int segment,ReadOnlySpan<float> input,ReadOnlySpan<float> original,Span<float> output,int rows,
            PeelDotProfile profile,Span<float> cache=default,Diagnostics? diagnostic=null)
        {
            var sess=segment switch {1=>a,2=>b,3=>c,_=>throw new ArgumentOutOfRangeException(nameof(segment))};
            if(rows<1||rows>PeelFeedForward.MaxRows||input.Length!=rows*model.Width||original.Length!=input.Length||
                output.Length!=input.Length||input.Overlaps(output)||original.Overlaps(output))
                throw new ArgumentException("Unexpected FF segment shape or aliases.");
            bool overlap=input.Overlaps(original,out int offset);
            if((segment==1&&(!overlap||offset!=0))||(segment!=1&&overlap))
                throw new ArgumentException("FF1 must use the original block input, FF2/3 require separate conv outputs.");
            if(!cache.IsEmpty&&(cache.Length!=model.OptionalWorkspaceElements(segment,rows)||input.Overlaps(cache)||
                original.Overlaps(cache)||output.Overlaps(cache)))
                throw new ArgumentException("Unexpected or aliased optional FF cache.");
            if(diagnostic!=null&&(diagnostic.Segment!=segment||diagnostic.Rows!=rows||diagnostic.Aliases(input)||
                diagnostic.Aliases(original)||diagnostic.Aliases(output)||diagnostic.Aliases(cache)))
                throw new ArgumentException("Incorrect or aliased FF diagnostics.");
            if(profile!=PeelDotProfile.ExactInt32&&profile!=PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));
            foreach(float v in original)if(!float.IsFinite(v))throw new ArgumentException("Nonfinite original block input.");
            var q=sess.Run(input,output,rows,profile,cache,diagnostic?.Ff);
            if(diagnostic!=null)output.CopyTo(diagnostic.AfterFf);
            if(segment==2)model.midpoint.RunInPlace(original,output,rows);
            else if(segment==3)model.terminal.RunInPlace(original,output,rows,diagnostic==null?default:diagnostic.Normalized.AsSpan(),math);
            return q;
        }
    }
}

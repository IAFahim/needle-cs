using System;
using System.Buffers.Binary;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelDepthwise
{
    internal const int MaxRows=1496;
    internal readonly int Node,Channels,Kernel,Radius;
    private readonly float[] weight,bias;
    internal int TensorBytes=>(weight.Length+bias.Length)*sizeof(float);
    internal const int ScratchBytes=0;
    private PeelDepthwise(int node,int channels,int kernel,float[] weight,float[] bias)
    {
        if(weight.Length!=channels*kernel||bias.Length!=channels)
            throw new InvalidDataException("Invalid depthwise shape");
        foreach(float v in weight)if(!float.IsFinite(v))throw new InvalidDataException("Weight must be finite");
        foreach(float v in bias)if(!float.IsFinite(v))throw new InvalidDataException("Bias must be finite");
        Node=node;Channels=channels;Kernel=kernel;Radius=kernel/2;
        this.weight=weight;this.bias=bias;
    }
    internal static PeelDepthwise Load(string directory,int node)
    {
        (int C,int K,string WH,string BH) identity=node switch
        {
            254 => (192,31,"d4a3d4909f9f5b80dcf7720c1c55e8dc54da0ec7654ffe040c95782582fb64bc","0e2e0032b1a15c8d45ebf80147b6c772c69b54f52a8013c9a3b4e180f79707fa"),
            322 => (192,31,"a0c6fc741578b01cfeb49b7785c4b5d31b0463df879715701659f17436948927","3fc0b4b15ceae24890ada286568ce7899fb43d3b9f801b4290fd8c46acc89c93"),
            507 => (192,31,"8078662d161873d0957f3205798540d18381c9d4b0e57e3ac53f16b3d83f4235","3b30ba49d2dbb1fa6bff87235098a7846456beafccc48318f6cc5a50dab07afc"),
            575 => (192,31,"34932d6044e076e65db664cc31edddc68ef96c7735906f084a536072bc00c12d","77c317d96f2156a27c717136f3cacc47cd665865e33546e5d479c5231f1bd3de"),
            802 => (256,31,"fa325b0de067d0d1fd391cebb912ee71e8e590ff5676e02e3b666bd0865d2a8b","7e2e8778993629480203ea464b13aef9c8796b963c1f80b56942fd47db0f3233"),
            870 => (256,31,"72516b135621d19b9214a3d4a155e353b6b491561c0e945b225b09f773c031ac","8ac955ad275813f96ee2d0363e7bd81837f9ddca228058857146f5c9d054e865"),
            1055 => (256,31,"cb225e78b9cfbda790ca82df77722ebe998178db64e36e31bde792fdd8522345","358d799f68b53a8935da834d443465fa76ed7bccf434f3114afc6b7fa7ca94fd"),
            1123 => (256,31,"5c6f72a155753fff7503f27de5a2c282315188b3b92580f98490b3ec32189c0e","1ef6e828a8f14e9dd67c301959df0aef6c2397cbb82daa5448292a7e3d3268a0"),
            1371 => (384,15,"9a2f2e0f3869ff40b0c2a5a9725b63fcb4f983cf10bbc1938f0539b6900e68ad","b7055229d3e36471f3b1b8da83c847730b43d7a70d174ec5eb207a2f0097cbe3"),
            1439 => (384,15,"91d4046f5c5ace6a1825bbe6ca5fdcbe1b212bf25c57afa1e9be582d17c4b0ae","6bd0ca5588548e24f2e3a6a872c963059deba202e8bb7c313f6e5d49c39c467d"),
            1624 => (384,15,"7db970508816bd99944bbe942ef2e6cdcfa6461b4b1884949f5d648503bc8403","db108e8742b076c263ef43ad40eb3812e34a90ee2c48408d4eb1d82d470ffd18"),
            1692 => (384,15,"e7f4345f3d105f21bc2c692ecf4fbd172d20bafd2f46cb7c26f4b3397f779344","a6ea84175829e2458dd30b386fa7fdf08ca22bd6e1cf01475d64df7b9dbee6ea"),
            1877 => (384,15,"246b83b744f7066c49db04cf628dfef69b06e1734fcb44e5c5a49537cc3513b1","047c21b45b9a3d3216a9164c429b32fd1782754cc0c65bf0d0069841116c27e8"),
            1945 => (384,15,"35a89142f2b8cc63768a2bcee1d979d4f2b7b79e4aec705a826377900eb3f048","0bdf492f2936b24d6dde4684d6cdd480d2db6f2fa363dee6da0c7e785b33aebf"),
            2193 => (512,15,"22a8c7e0c84010007adbb5370f919509e0eb64907c734fe9d8bb966a3f2beb45","09a0e91ed5fc00ecd2969b1c9763ebf8d687f5be489af89c103bb46def03911e"),
            2261 => (512,15,"8bda649632d2f24e6e32642fb60bfd45d69f5ec8da3a430c6e274ad1cdd01088","c1594735a02a7631e695e85720e270f57f557e5cba944949bbe94e5e33aa8ef7"),
            2446 => (512,15,"591b66e04d4f59b356e617a6f80d2ef4345d742c32962cd01f1d7c6da931d232","3228c4f2d5f35205afaa65009153410a9fa475352afb764d2c1dad72a3e18028"),
            2514 => (512,15,"a3f461ac38543cbd939be242b7539d77771d73ccebc36288400da93b2fbe20a2","242718f10cf184c917eb75fb91df248c8c7978bfb911267fb2f2476439b7ff2f"),
            2699 => (512,15,"db27e8ed3da8f16c693ac439c5df3640e09b9555711798b06e54bd6de4acef30","90edd5f99d65454a8e75e52ae02553cbb3de1ff8348de1dc5fcdef742d07e647"),
            2767 => (512,15,"292c9c457a8158a39542da785f6792d85b757efaaa68d8df9bd568d96444290a","e1dc0457e115a89d5239f808df66721c7b41a7dc3d114fc3a08a9137b9ad8c42"),
            2952 => (512,15,"6e4c2874f1aa58bef5ed5e3c8ea58060def3f32a8fbf382eb8973c10a0b56dec","0a30c9c39a1f73b6e568b87bb07d4434652046ae8af2903d9a42a5b6ee6d8b95"),
            3020 => (512,15,"ca9aeb731e9cef04eaeb66e27db77d92543384fa61bafe1252901ed0779e5dc5","bf9de999e1bab616a7b7ee617c742925c14eb1f367925b7f4beb84df7b649b30"),
            3255 => (384,15,"9adad43c3f5f57b24dd79948edbd1321dac698ea91fe9f0cbd73edf18c416d6c","afe829cddf4831458fb50c675ed8d362755f19d3ee15228b820e53ca499f20ae"),
            3323 => (384,15,"de9d88b45ecbfc4227361cd56e767574e12a9ea3937a468d0d2f606fccacd725","37e1703ab95cf4bc2e2a41c35d56196a5f8ec0040f642a60fbf737748eb43f5b"),
            3508 => (384,15,"e38b5f5b4196aad19fe6612249308717bdbf3e3a8fca035f608272ab70f9ffc4","c4a2c24e41898d89d06df4da34065ddc2341a7d852739ccbb12e5bef17f3cfd2"),
            3576 => (384,15,"7228336346e8d6c0aa3dfbdbddeff699a55fdccd5a9e9a8afa64eeb5b2cfa95a","c3fae1ec31bfd391c1caa07b0553dcfa0cc42ab34b1d0a093dfc3a83131c4f98"),
            3761 => (384,15,"79c81f01b39bb980e1fbfae88ceb138a1d418b805f5d5dff7d00ddc4f47dde46","698384585027928974ea479dcdd621e97cf9c65e9d2a601f51137b242a7aeaa7"),
            3829 => (384,15,"9c845531587941b1a655bbb8d9e425d0229131c450109d0e3f87cdd11fceb47d","d5eeee5f739b32202da7b7e2f336f17cb589d57fbd694bcce547151351628df8"),
            4064 => (256,31,"b8090530eaaf099a7f5f13d6da178a7bf7bb9004e1db1fd8126f945af392dc70","260ea9bec52713f11b5420a84bf0e72792326ffc780172c0a3fa5ad3b5a41c8b"),
            4132 => (256,31,"3275cbb0bf00fe8b1e9db34e57232ac70593b9d4cc584f761eee748fcd795852","4cfbd32e608f755e12312099a16e05b996672156da7098ddb85ef4f234d5db9f"),
            4317 => (256,31,"b687fc8c663578e82b8e7b62f9f5c126279804eba3cd2df2b060a2d8647d3747","7a0193f377c78e367cdc2cee467e9f95676556cd06df9de758a187317ac36b22"),
            4385 => (256,31,"1e065a4f36918f626eed883aede16e0fb31828c1c0cd37d8d731b3017c3be928","70bd5d0e779c5725db1a6bb1531e809faab4d23a5ffd3d57039fd0ed25b656d2"),
            _=>throw new ArgumentOutOfRangeException(nameof(node),"Unknown pinned depthwise Conv node")
        };
        return new PeelDepthwise(node,identity.C,identity.K,
            Read(directory,node+".weights.f32",identity.C*identity.K,identity.WH),
            Read(directory,node+".bias.f32",identity.C,identity.BH));
    }
    private static float[] Read(string directory,string filename,int count,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,filename));
        if(raw.Length!=count*4||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected pinned depthwise tensor: "+filename);
        var result=new float[count];
        for(int i=0;i<count;++i)
            result[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return result;
    }

    internal void Run(ReadOnlySpan<float> input,ReadOnlySpan<byte> invalid,
        Span<float> output,bool vector=true)
    {
        int rows=invalid.Length,c=Channels,kernel=Kernel,r=Radius;
        if(rows<1||rows>MaxRows||input.Length!=rows*c||output.Length!=input.Length)
            throw new ArgumentException("Expected T,1,C input/output and 1,1,T mask");
        if(input.Overlaps(output)||invalid.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Output must not alias input or mask");
        int valid=rows;
        bool prefix=true,seenInvalid=false;
        for(int t=0;t<rows;++t)
        {
            byte m=invalid[t];
            if(m>1)throw new ArgumentException("Mask must contain 0 or 1");
            if(m==1)
            {
                if(!seenInvalid){seenInvalid=true;valid=t;}
                continue;
            }
            if(seenInvalid)prefix=false;
            int pos=t*c;
            for(int p=0;p<c;++p)
                if(!float.IsFinite(input[pos+p]))throw new ArgumentException("Unmasked input must be finite");
        }
        int effective=prefix?valid:rows;
        int lanes=Vector<float>.Count;
        bool simd=vector&&Vector.IsHardwareAccelerated;
        for(int t=0;t<rows;++t)
        {
            int lo=Math.Max(0,r-t),hi=Math.Min(kernel,effective+r-t),dst=t*c;
            int ch=0;
            if(simd)
            {
                for(;ch+lanes<=c;ch+=lanes)
                {
                    var acc=Vector<float>.Zero;
                    if(prefix)
                    {
                        for(int k=lo;k<hi;++k)
                        {
                            var xv=new Vector<float>(input.Slice((t+k-r)*c+ch,lanes));
                            var wv=new Vector<float>(weight.AsSpan(k*c+ch,lanes));
                            acc=Vector.Add(acc,Vector.Multiply(xv,wv));
                        }
                    }
                    else
                    {
                        for(int k=lo;k<hi;++k)
                        {
                            int index=t+k-r;
                            if(invalid[index]!=0)continue;
                            var xv=new Vector<float>(input.Slice(index*c+ch,lanes));
                            var wv=new Vector<float>(weight.AsSpan(k*c+ch,lanes));
                            acc=Vector.Add(acc,Vector.Multiply(xv,wv));
                        }
                    }
                    Vector.Add(acc,new Vector<float>(bias.AsSpan(ch,lanes))).CopyTo(output.Slice(dst+ch,lanes));
                }
            }
            for(;ch<c;++ch)
            {
                float sum=0f;
                for(int k=lo;k<hi;++k)
                {
                    int index=t+k-r;
                    if(!prefix&&invalid[index]!=0)continue;
                    float product=input[index*c+ch]*weight[k*c+ch];
                    sum=sum+product;
                }
                output[dst+ch]=sum+bias[ch];
            }
        }
    }
}

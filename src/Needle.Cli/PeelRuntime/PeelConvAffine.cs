using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;

namespace Needle.Experimental.Peel;

internal sealed partial class PeelConvAffine
{
    internal const int MaxRows=1496;
    internal readonly int Node,Input,Output;
    private readonly sbyte[] weights;
    private readonly float[] scale,bias;
    private readonly int[] weightSum;
    internal int TensorBytes=>weights.Length+sizeof(float)*(scale.Length+bias.Length);
    internal int SumBytes=>sizeof(int)*weightSum.Length;

    private PeelConvAffine(int node,int input,int output,sbyte[] w,float[] sc,float[] b)
    {
        if(input!=192&&input!=256&&input!=384&&input!=512||output!=input&&output!=2*input||
            w.Length!=input*output||sc.Length!=output||b.Length!=output)
            throw new InvalidDataException("Unexpected convolution affine tensor shape.");
        Node=node;Input=input;Output=output;weights=w;scale=sc;bias=b;
        weightSum=new int[output];
        for(int j=0;j<output;++j)
        {
            if(!float.IsFinite(sc[j])||sc[j]<=0f||!float.IsFinite(b[j]))
                throw new InvalidDataException("Invalid pinned scale/bias.");
            int sum=0;
            for(int k=0;k<input;++k)
            {
                int v=w[j*input+k];
                if(v==-128)throw new InvalidDataException("Unexpected -128 pinned weight.");
                sum+=v;
            }
            weightSum[j]=sum;
        }
    }
    internal static PeelConvAffine Load(string directory,int node)
    {
        (int D,int O,string W,string S,string B) id=node switch
        {
            238=>(192,384,"fad958f287d3e5157287fbc13ec0a78741829c96dbad1c06fc3a96ae71461569","bcd33311f0849b72be8ca2a0de9a704d2a7ea5bbac81e459a2cd072584896f96","4d55641e5fb71cc74b10960816a82566ad8ba70c7430e4cee4a05c218ae811a3"),
            265=>(192,192,"f41cad2fc191550be78f495ddbbf59ba8d4fe51d0049ef4ec1ef5d4b369f59ae","4a5519f025fcb864771935f3dbbf9cc9a75e2e40549683369ae43d07a3de849c","98d079ed077084104462d20395c6332c4f6eaf1f4efd20959b3b44a006e72e4c"),
            786=>(256,512,"11c44237d7ef7768edb810f20dedf497d22ed85caa232fa93f451619a768bc33","df2e28153a42b3602268db86da92eb1595e3ae49cec0158e238e6ecc36fd6730","35f2f7563db68165bf9ec65c4181b4a67efb054f234cb3f4c2ff2a9b0fd745f4"),
            813=>(256,256,"57328e346d20ef0651a955bc443806b8e51edaae1c6b7b3a079b4ed56586a918","9a3c9ca71b26ce65d3a4a4beed5d363b6bf9048c95f1c34094420b31d9c41817","86e6c4d235048df0ef2f3ca4689d7b77ee7d29ecf4dfe1dc765eb1db32c2d981"),
            1355=>(384,768,"5be0ca27ca80f2f80999a6142a9abba8cf5bdc2e5667906b29a460283ab6aa00","72e302b648df501f7451e0217b2351be5548b7061c557108737162a0000fcb0d","cb40225abe74369af0c70a45c317572eb8c127b3ef7ca67e52c8f55aaa4bb534"),
            1382=>(384,384,"0e21e24e4a10db488668dd2986f2078c2bdd1eb8a2c994b634193edd46f4c3db","4138a20659de784b3902068041aa5e79c1bad053ad8e0d228076f6ce21c573e5","3c7b8cb301addbf817a16ac1f751d2ecd81f45c1a9ab6d0b7e0c585195a72b33"),
            2177=>(512,1024,"9ddc4c3db42dbabf93a8e66e86fa42e24861dbd876ec0c9c6bb9dde8853be1c5","3265210f01d75127d523a79daf8daab80bfd227aaea2e2a4441359bb0c4ba888","46aeafcd6b4305d883587dd12519a6684120dd250594780e76abfb4ff9c27b2a"),
            2204=>(512,512,"0672811e27484545c3550a84ff7e32b0aabd2efea8e9422ce8e1afee91c0c0ea","61b2b53c96bd98a9d3107eaad93238855841e75dab3a893abe694a1ac7c63d68","6d4c70ac0bfda1770cebc59b0b721abeb9bd1f9f05ec37a61bd9b1ffc1fcd761"),
            _=>throw new ArgumentOutOfRangeException(nameof(node),"Unqualified pinned convolution affine node.")
        };
        string prefix=node.ToString(System.Globalization.CultureInfo.InvariantCulture)+"-";
        byte[] raw=Read(directory,prefix+"weights.i8",id.D*id.O,id.W);
        var w=new sbyte[raw.Length];Buffer.BlockCopy(raw,0,w,0,raw.Length);
        return new PeelConvAffine(node,id.D,id.O,w,
            ReadFloats(directory,prefix+"scale.f32",id.O,id.S),
            ReadFloats(directory,prefix+"bias.f32",id.O,id.B));
    }
    private static byte[] Read(string directory,string name,int bytes,string sha)
    {
        byte[] raw=File.ReadAllBytes(Path.Combine(directory,name));
        if(raw.Length!=bytes||!Convert.ToHexString(SHA256.HashData(raw)).Equals(sha,StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Wrong pinned convolution affine tensor "+name);
        return raw;
    }
    private static float[] ReadFloats(string directory,string name,int n,string sha)
    {
        byte[] raw=Read(directory,name,n*4,sha);var result=new float[n];
        for(int i=0;i<n;++i)result[i]=BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i*4,4)));
        return result;
    }

    internal sealed class Session
    {
        private readonly PeelConvAffine model;
        private readonly byte[] q;
        internal int ScratchPayloadBytes=>q.Length;
        internal Session(PeelConvAffine model)
        {
            this.model=model??throw new ArgumentNullException(nameof(model));q=new byte[model.Input];
        }
        internal (float Scale,int Zero) Run(ReadOnlySpan<float> x,Span<float> y,int rows,PeelDotProfile profile,
            PeelDotBackend backend=PeelDotBackend.Automatic,Span<byte> quantized=default,Span<float> raw=default)
        {
            int D=model.Input,O=model.Output;
            if(rows<1||rows>MaxRows||x.Length!=rows*D||y.Length!=rows*O||x.Overlaps(y))
                throw new ArgumentException("Expected T,1,D and T,1,O disjoint matrices.");
            if(!raw.IsEmpty&&(raw.Length!=y.Length||x.Overlaps(raw)||y.Overlaps(raw)))
                throw new ArgumentException("Wrong or aliased raw-affine diagnostic.");
            if(!quantized.IsEmpty&&(quantized.Length!=x.Length||MemoryMarshal.AsBytes(x).Overlaps(quantized)||
                MemoryMarshal.AsBytes(y).Overlaps(quantized)||MemoryMarshal.AsBytes(raw).Overlaps(quantized)))
                throw new ArgumentException("Wrong or aliased quantized diagnostic.");
            if(profile!=PeelDotProfile.ExactInt32&&profile!=PeelDotProfile.LegacySaturatingPairs)
                throw new ArgumentOutOfRangeException(nameof(profile));
            bool sat=profile==PeelDotProfile.LegacySaturatingPairs;
            bool avx=backend switch
            {
                PeelDotBackend.Automatic=>sat&&Avx2.IsSupported,
                PeelDotBackend.Scalar=>false,
                PeelDotBackend.Avx2 when !sat=>throw new ArgumentException("AVX2 legacy pair kernel requires legacy profile."),
                PeelDotBackend.Avx2 when !Avx2.IsSupported=>throw new PlatformNotSupportedException("AVX2 disabled."),
                PeelDotBackend.Avx2=>true,
                _=>throw new ArgumentOutOfRangeException(nameof(backend))
            };
            float lo=0f,hi=0f;
            foreach(float v in x)
            {
                if(!float.IsFinite(v)||v< -32768f||v>32768f)
                    throw new ArgumentException("Affine input must be finite and bounded.");
                lo=MathF.Min(lo,v);hi=MathF.Max(hi,v);
            }
            float s=lo==hi?1f:(hi-lo)/255f;
            if(!float.IsFinite(s)||s<=0f)throw new ArgumentException("Unrepresentable affine range.");
            int z=(int)Math.Clamp(MathF.Round(-lo/s,MidpointRounding.ToEven),0f,255f);
            for(int r=0;r<rows;++r)
            {
                int xi=r*D,yi=r*O;
                for(int k=0;k<D;++k)
                    q[k]=(byte)Math.Clamp(MathF.Round(x[xi+k]/s,MidpointRounding.ToEven)+z,0f,255f);
                if(!quantized.IsEmpty)q.AsSpan().CopyTo(quantized.Slice(xi,D));
                for(int j=0;j<O;++j)
                {
                    int wb=j*D;
                    int dot=avx?DotLegacyAvx2(ref q[0],ref model.weights[wb],D):DotScalar(q,model.weights,wb,D,sat);
                    dot-=z*model.weightSum[j];
                    float value=(float)dot*(s*model.scale[j]);
                    y[yi+j]=value+model.bias[j];
                    if(!raw.IsEmpty)raw[yi+j]=value;
                }
            }
            return(s,z);
        }
        private static int DotScalar(byte[] q,sbyte[] w,int wb,int D,bool sat)
        {
            int sum=0;
            for(int k=0;k<D;k+=2)
            {
                int pair=q[k]*w[wb+k]+q[k+1]*w[wb+k+1];
                sum+=sat?Math.Clamp(pair,short.MinValue,short.MaxValue):pair;
            }
            return sum;
        }
        private static int DotLegacyAvx2(ref byte q,ref sbyte w,int D)
        {
            var ones=Vector256.Create((short)1);
            var a=Vector256<int>.Zero;var b=Vector256<int>.Zero;
            for(int k=0;k<D;k+=64)
            {
                var first=Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref q,(nuint)k),Vector256.LoadUnsafe(ref w,(nuint)k));
                var second=Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref q,(nuint)(k+32)),Vector256.LoadUnsafe(ref w,(nuint)(k+32)));
                a=Avx2.Add(a,Avx2.MultiplyAddAdjacent(first,ones));
                b=Avx2.Add(b,Avx2.MultiplyAddAdjacent(second,ones));
            }
            return Vector256.Sum(Avx2.Add(a,b));
        }
    }
}

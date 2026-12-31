using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class ChotuSpeechKernelTests
{
    const uint Poison = 0xffffffff;

    static readonly (int K, int N)[] Shapes =
    [
        (96,288), (96,96), (96,384), (192,96),
        (160,480), (160,160), (160,640), (320,160),
        (96,32), (96,160), (160,88), (440,120),
        (120,240), (240,120), (120,240), (240,120),
        (120,240), (240,120), (120,240), (240,120),
        (120,49), (48,772), (48,514)
    ];

    static uint Pattern(int i, int seed)
    {
        uint payload = (uint)(i + seed);
        return (i & 7) switch
        {
            0 => 0u,
            1 => 0x80000000u,
            2 => 0x7fc00000u | (payload & 0x003fffffu),
            3 => 0x3f800000u | (payload & 0x007fffffu),
            4 => 0xbf800000u | (payload & 0x007fffffu),
            5 => 1u,
            6 => 0x80000001u,
            _ => 0x3e800000u | (payload & 0x007fffffu),
        };
    }

    [Fact]
    public void EveryChotuPackedWeightShapeOverwritesPoisonAndPositiveZeroPads()
    {
        int packed = 0, padding = 0, seed = 0;
        foreach (var (k,n) in Shapes)
        {
            seed++;
            uint[] sourceBits = Enumerable.Range(0,k*n).Select(i => Pattern(i,seed)).ToArray();
            float[] weights = MemoryMarshal.Cast<uint,float>(sourceBits.AsSpan()).ToArray();
            int length = ((n + 15) / 16) * 16 * k;
            Assert.Equal(length,SpeechKernels.PackedLength(k,n));
            uint[] destination = Enumerable.Repeat(Poison,length+2).ToArray();
            fixed (uint* dst = destination)
                SpeechKernels.Pack(weights,k,n,(float*)(dst+1));
            Assert.Equal(Poison,destination[0]);
            Assert.Equal(Poison,destination[^1]);
            for (int i=0;i<length;i++)
            {
                int panel = i/(k*16), row = (i%(k*16))/16, col = panel*16+i%16;
                uint expected = col<n ? sourceBits[row*n+col] : 0u;
                Assert.Equal(expected,destination[i+1]);
                if (col>=n) padding++;
            }
            Assert.Equal(sourceBits,MemoryMarshal.Cast<float,uint>(weights.AsSpan()).ToArray());
            packed+=length;
        }
        Assert.Equal(747008,packed);
        Assert.Equal(15528,padding);
    }

    sealed class Fixture : IDisposable
    {
        readonly MemoryStream graph = new();
        readonly string path;
        readonly Dictionary<string,uint[]> payloads = new(StringComparer.Ordinal);
        public string Path => path;
        public uint[] this[string name] => payloads[name];

        static void Varint(Stream dest, ulong value)
        {
            while (value>=128)
            {
                dest.WriteByte((byte)(value | 128));
                value >>= 7;
            }
            dest.WriteByte((byte)value);
        }

        static void Scalar(Stream dest,int field,ulong value)
        {
            Varint(dest,(ulong)(field<<3));
            Varint(dest,value);
        }

        static void Bytes(Stream dest,int field,byte[] bytes)
        {
            Varint(dest,(ulong)((field<<3)|2));
            Varint(dest,(ulong)bytes.Length);
            dest.Write(bytes);
        }

        void Add(string name,params int[] dims)
        {
            int count=dims.Aggregate(1,(a,b)=>checked(a*b));
            uint[] bits=Enumerable.Range(0,count).Select(i=>Pattern(i,payloads.Count+1)).ToArray();
            payloads.Add(name,bits);
            byte[] raw=new byte[checked(count*4)];
            for(int i=0;i<count;i++) BinaryPrimitives.WriteUInt32LittleEndian(raw.AsSpan(i*4,4),bits[i]);
            using var tensor=new MemoryStream();
            foreach(int dim in dims) Scalar(tensor,1,(ulong)dim);
            Scalar(tensor,2,1);
            Bytes(tensor,8,Encoding.UTF8.GetBytes(name));
            Bytes(tensor,9,raw);
            Bytes(graph,5,tensor.ToArray());
        }

        void Block(string prefix,int dim,int hidden,string qkv,string output,string up,string down)
        {
            Add(prefix+"norm1.weight",dim); Add(prefix+"norm1.bias",dim);
            Add(qkv,dim,3*dim); Add(prefix+"qkv.bias",3*dim);
            Add(output,dim,dim); Add(prefix+"out_proj.bias",dim);
            Add(prefix+"norm2.weight",dim); Add(prefix+"norm2.bias",dim);
            Add(up,dim,2*hidden); Add(prefix+"ffn.w_gate_up.bias",2*hidden);
            Add(down,hidden,dim); Add(prefix+"ffn.w_down.bias",dim);
        }

        public Fixture(bool wrongPhiCount=false,bool omitMinPhaseScale=false)
        {
            Add("pred.emb.weight",179,96);
            Add("/Constant_23_output_0",1,12); Add("/Constant_307_output_0",1,20);
            string[] encEmb=["onnx::Add_3408","onnx::Add_3473","onnx::Add_3522","onnx::Add_3571"];
            string[] encSk=["onnx::Expand_3434","onnx::Expand_3487","onnx::Expand_3536","onnx::Expand_3585"];
            string[] encSv=["onnx::Expand_3438","onnx::Expand_3491","onnx::Expand_3540","onnx::Expand_3589"];
            string[] decEmb=["onnx::Add_3634","onnx::Add_3699","onnx::Add_3748","onnx::Add_3797"];
            string[] decSk=["onnx::Expand_3660","onnx::Expand_3713","onnx::Expand_3762","onnx::Expand_3811"];
            string[] decSv=["onnx::Expand_3664","onnx::Expand_3717","onnx::Expand_3766","onnx::Expand_3815"];
            for(int i=0;i<4;i++)
            {
                Add(encEmb[i],1,1,96); Add(encSk[i],1,4,2,24); Add(encSv[i],1,4,2,24);
                Add(decEmb[i],1,1,160); Add(decSk[i],1,4,2,40); Add(decSv[i],1,4,2,40);
            }
            Block("pred.encoder.",96,192,"onnx::MatMul_3409","onnx::MatMul_3448","onnx::MatMul_3449","onnx::MatMul_3458");
            Block("pred.decoder.",160,320,"onnx::MatMul_3635","onnx::MatMul_3674","onnx::MatMul_3675","onnx::MatMul_3684");
            Add("onnx::MatMul_3620",96,32); Add("pred.dur_head.0.bias",32);
            Add("onnx::MatMul_3621",32,1); Add("pred.dur_head.2.bias",1);
            Add("onnx::MatMul_3632",102,160); Add("pred.dec_in.bias",160);
            Add("pred.dec_spk_proj.weight",160,128); Add("pred.dec_spk_proj.bias",160);
            Add("pred.dec_film.0.weight",16,128); Add("pred.dec_film.0.bias",16);
            Add("pred.dec_film.2.weight",1280,16); Add("pred.dec_film.2.bias",1280);
            Add("onnx::MatMul_3846",160,88); Add("pred.out_head.bias",88);
            Add("pred.mcep_mean",48); Add("pred.mcep_std",48);
            Add("pred.lf0_mean",1); Add("pred.lf0_std",1);
            Add("onnx::MatMul_3916",440,120); Add("voc.stem.0.bias",120);
            Add("voc.stem.1.weight",1,1,120); Add("voc.stem.1.bias",1,1,120);
            string[] pw1=["onnx::MatMul_3929","onnx::MatMul_3941","onnx::MatMul_3953","onnx::MatMul_3965"];
            string[] pw2=["onnx::MatMul_3931","onnx::MatMul_3943","onnx::MatMul_3955","onnx::MatMul_3967"];
            for(int i=0;i<4;i++)
            {
                string prefix=$"voc.blocks.{i}.";
                Add(prefix+"dwconv.weight",120,1,7); Add(prefix+"dwconv.bias",120);
                Add(prefix+"norm.weight",1,120,1); Add(prefix+"norm.bias",1,120,1);
                Add(pw1[i],120,240); Add(prefix+"pw1.bias",240);
                Add(pw2[i],240,120); Add(prefix+"pw2.bias",120);
            }
            Add("voc.voc_film.0.weight",16,128); Add("voc.voc_film.0.bias",16);
            Add("voc.voc_film.2.weight",960,16); Add("voc.voc_film.2.bias",960);
            Add("voc.out_norm.weight",1,1,120); Add("voc.out_norm.bias",1,1,120);
            Add("onnx::MatMul_3969",120,48); Add("onnx::MatMul_3968",120,1);
            Add("voc.head0.bias",48); Add("voc.tilt_head.bias",1);
            Add("onnx::MatMul_3996",48,771); Add("onnx::MatMul_3995",48,1);
            Add("voc.head2.bias",771); Add("voc.creak_head.bias",1);
            Add("voc.phi_fused",48,wrongPhiCount ? 513 : 514); Add("voc.bap_mat",5,257);
            Add("voc.noise_re",64,257); Add("voc.noise_im",64,257);
            Add("voc.creak_re",32,257); Add("voc.creak_im",32,257);
            Add("onnx::Mul_3979",1,1,512); if(!omitMinPhaseScale) Add("voc.min_phase_scale",1);
            using var model=new MemoryStream();
            Bytes(model,7,graph.ToArray());
            path=System.IO.Path.Combine(System.IO.Path.GetTempPath(),"needle-chotu-pack-"+Guid.NewGuid().ToString("N")+".onnx");
            try { File.WriteAllBytes(path,model.ToArray()); }
            catch { File.Delete(path); throw; }
        }

        public void Dispose() { graph.Dispose(); File.Delete(path); }
    }

    [Fact]
    public void PublicSyntheticChotuLoadOwnsEveryPackedWeightBit()
    {
        using var fixture=new Fixture();
        using var model=ChotuModel.Load(fixture.Path);
        File.Delete(fixture.Path);
        int cells=0, calls=0;
        void Check(float* actual,int k,int n,Func<int,int,uint> expected)
        {
            int count=((n+15)/16)*16*k;
            for(int i=0;i<count;i++)
            {
                int panel=i/(k*16), row=i%(k*16)/16, col=panel*16+i%16;
                Assert.Equal(col<n ? expected(row,col) : 0u,((uint*)actual)[i]);
            }
            cells+=count; calls++;
        }
        void Direct(float* actual,int k,int n,string key)
        {
            uint[] bits=fixture[key];
            Check(actual,k,n,(r,c)=>bits[r*n+c]);
        }
        void Joined(float* actual,int k,int mainWidth,string main,string extra)
        {
            uint[] a=fixture[main], b=fixture[extra];
            Check(actual,k,mainWidth+1,(r,c)=>c<mainWidth?a[r*mainWidth+c]:b[r]);
        }
        Direct(model.Enc.Qkv,96,288,"onnx::MatMul_3409");
        Direct(model.Enc.Out,96,96,"onnx::MatMul_3448");
        Direct(model.Enc.Up,96,384,"onnx::MatMul_3449");
        Direct(model.Enc.Down,192,96,"onnx::MatMul_3458");
        Direct(model.Dec.Qkv,160,480,"onnx::MatMul_3635");
        Direct(model.Dec.Out,160,160,"onnx::MatMul_3674");
        Direct(model.Dec.Up,160,640,"onnx::MatMul_3675");
        Direct(model.Dec.Down,320,160,"onnx::MatMul_3684");
        Direct(model.Dur0,96,32,"onnx::MatMul_3620");
        Direct(model.DecInToken,96,160,"onnx::MatMul_3632");
        Direct(model.OutHead,160,88,"onnx::MatMul_3846");
        Direct(model.Stem,440,120,"onnx::MatMul_3916");
        string[] pw1=["onnx::MatMul_3929","onnx::MatMul_3941","onnx::MatMul_3953","onnx::MatMul_3965"];
        string[] pw2=["onnx::MatMul_3931","onnx::MatMul_3943","onnx::MatMul_3955","onnx::MatMul_3967"];
        for(int i=0;i<4;i++)
        {
            Direct(model.VocBlocksW[i].Pw1,120,240,pw1[i]);
            Direct(model.VocBlocksW[i].Pw2,240,120,pw2[i]);
        }
        Joined(model.Head0,120,48,"onnx::MatMul_3969","onnx::MatMul_3968");
        Joined(model.Head2,48,771,"onnx::MatMul_3996","onnx::MatMul_3995");
        Direct(model.Phi,48,514,"voc.phi_fused");
        Assert.Equal(23,calls);
        Assert.Equal(747008,cells);
        Assert.Equal(3583060L,model.WeightBytes);
    }

    [Theory]
    [InlineData(true,false,"tensor voc.phi_fused has 24624 values, expected 24672 (48x514); this engine reads the v0.3 fp32 export")]
    [InlineData(false,true,"Chotu-TTS model is missing scalar voc.min_phase_scale")]
    public void RejectedLateTensorPreservesErrorAndAllowsFreshValidLoad(bool wrongPhiCount,bool omitMinPhaseScale,string expected)
    {
        using var invalid=new Fixture(wrongPhiCount,omitMinPhaseScale);
        var error=Assert.Throws<InvalidDataException>(() =>
        {
            using var rejected=ChotuModel.Load(invalid.Path);
        });
        Assert.Equal(expected,error.Message);
        using var valid=new Fixture();
        using var recovered=ChotuModel.Load(valid.Path);
        Assert.Equal(3583060L,recovered.WeightBytes);
        Assert.Equal(valid["voc.phi_fused"][0],((uint*)recovered.Phi)[0]);
        Assert.Equal(0u,((uint*)recovered.Phi)[SpeechKernels.PackedLength(48,514)-1]);
    }
}

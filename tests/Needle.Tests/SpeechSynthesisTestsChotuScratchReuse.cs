using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

[Collection(nameof(SpeechTests))]
public sealed unsafe class SpeechSynthesisTestsChotuScratchReuse
{
    readonly ITestOutputHelper report;
    public SpeechSynthesisTestsChotuScratchReuse(ITestOutputHelper report) => this.report = report;

    sealed class Fixture : IDisposable
    {
        readonly MemoryStream graph = new();
        readonly string path;
        public string Path => path;

        static void Varint(Stream dest, ulong value)
        {
            while (value >= 128)
            {
                dest.WriteByte((byte)(value | 128));
                value >>= 7;
            }
            dest.WriteByte((byte)value);
        }

        static void Scalar(Stream dest, int field, ulong value)
        {
            Varint(dest, (ulong)(field << 3));
            Varint(dest, value);
        }

        static void Bytes(Stream dest, int field, byte[] bytes)
        {
            Varint(dest, (ulong)((field << 3) | 2));
            Varint(dest, (ulong)bytes.Length);
            dest.Write(bytes);
        }

        static float Value(string name, int i, uint sample)
        {
            float small = ((int)(sample >> 27) - 16) / 1024f;
            if (name == "pred.dur_head.2.bias") return 1.7917595f;
            if (name == "onnx::MatMul_3621") return 0f;
            if (name == "pred.mcep_mean") return 0.25f + (i % 7) / 32f;
            if (name == "pred.mcep_std") return 0.5f;
            if (name == "pred.lf0_mean") return 5f;
            if (name == "pred.lf0_std") return 0.125f;
            if (name == "voc.min_phase_scale") return 0.125f;
            if (name == "onnx::Mul_3979") return 0.75f;
            if (name == "voc.bap_mat") return 0.2f;
            if (name == "voc.noise_re" && i % 257 == 0) return 0.125f;
            if (name.EndsWith("norm1.weight", StringComparison.Ordinal) ||
                name.EndsWith("norm2.weight", StringComparison.Ordinal) ||
                name.EndsWith("norm.weight", StringComparison.Ordinal) ||
                name == "voc.stem.1.weight") return 1f + small;
            return small;
        }

        void Add(string name, params int[] dims)
        {
            int count = dims.Aggregate(1, (a, b) => checked(a * b));
            uint state = 2166136261u;
            foreach (char c in name) state = unchecked((state ^ c) * 16777619u);
            var raw = new byte[checked(count * 4)];
            for (int i = 0; i < count; i++)
            {
                state = unchecked(state * 1664525u + 1013904223u);
                BinaryPrimitives.WriteInt32LittleEndian(raw.AsSpan(i * 4, 4), BitConverter.SingleToInt32Bits(Value(name, i, state)));
            }
            using var tensor = new MemoryStream();
            foreach (int dim in dims) Scalar(tensor, 1, (ulong)dim);
            Scalar(tensor, 2, 1);
            Bytes(tensor, 8, Encoding.UTF8.GetBytes(name));
            Bytes(tensor, 9, raw);
            Bytes(graph, 5, tensor.ToArray());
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

        public Fixture()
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
            Add("voc.phi_fused",48,514); Add("voc.bap_mat",5,257);
            Add("voc.noise_re",64,257); Add("voc.noise_im",64,257);
            Add("voc.creak_re",32,257); Add("voc.creak_im",32,257);
            Add("onnx::Mul_3979",1,1,512); Add("voc.min_phase_scale",1);
            using var model=new MemoryStream();
            Bytes(model,7,graph.ToArray());
            path=System.IO.Path.Combine(System.IO.Path.GetTempPath(),"needle-chotu-scratch-"+Guid.NewGuid().ToString("N")+".onnx");
            try { File.WriteAllBytes(path,model.ToArray()); }
            catch { File.Delete(path); throw; }
        }


        public void Dispose() { graph.Dispose(); File.Delete(path); }
    }

    const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic;
    const float Sentinel = 12345f;
    const int Guard = 8, Duration = 6;

    static int FrameCapacity(ChotuStream stream) => (int)typeof(ChotuStream).GetField("maxFrames", Fields)!.GetValue(stream)!;
    static nint Scratch(ChotuStream stream, string name) => (nint)Pointer.Unbox(typeof(ChotuStream).GetField(name, Fields)!.GetValue(stream)!);

    static long WorkCapacity(ChotuStream stream)
    {
        object arena = typeof(ChotuStream).GetField("work", Fields)!.GetValue(stream)!;
        byte* end = (byte*)Pointer.Unbox(typeof(Arena).GetField("end", Fields)!.GetValue(arena)!);
        return end - ((Arena)arena).Base;
    }

    static long OriginalCapacity(int n, int f)
    {
        int pad = (122 + 2 + Math.Max(n, f) + 8 + 32 + 15) / 16 * 16;
        long[] sizes =
        [
            n * 96L, n * 96L, Math.Max(n * 288L, f * 480L), Math.Max(n * 96L, f * 160L),
            Math.Max(n * 384L, f * 640L), Math.Max(n * 96L, f * 160L), 4L * pad,
            pad * 160L, 16, n * 24L, f * 40L, n, n, n * 160L, f * 160L, f * 160L,
            f * 88L, (f + 4L) * 88, f * 48L, f * 120L, f * 120L, (f + 48L) * 120,
            f * 240L, f * 49L, f * 772L, f * 514L, 512, 257, 257, 512
        ];
        return sizes.Sum(x => x * 4 + 128);
    }

    static long Saved(int f) => f * 514L * 4 + 128;

    static float[] Voice()
    {
        var voice = new float[ChotuModel.VoiceDim];
        for (int i = 0; i < voice.Length; i++) voice[i] = ((i * 17) % 31 - 15) / 512f;
        return voice;
    }

    static void Poison(ChotuStream stream)
    {
        int f = FrameCapacity(stream), n = stream.MaxTokens;
        var poison = BitConverter.Int32BitsToSingle(unchecked((int)0xffffffff));
        int ffn = Math.Max(n * 2 * ChotuModel.EncHidden, f * 2 * ChotuModel.DecHidden);
        int env = f * 2 * ChotuModel.Bins;
        new Span<float>((float*)Scratch(stream, "ffn"), ffn).Fill(poison);
        new Span<float>((float*)Scratch(stream, "env"), env).Fill(poison);
    }

    static float[] Render(ChotuStream stream, int[] ids, int commit, bool exact, bool poison)
    {
        if (poison) Poison(stream);
        int expected = Duration * commit * ChotuModel.Hop;
        int capacity = exact ? expected : ChotuStream.MaxSamples(commit);
        var buffer = new float[capacity + 2 * Guard];
        Array.Fill(buffer, Sentinel);
        int written = stream.Step(ids, commit, buffer.AsSpan(Guard, capacity));
        Assert.Equal(expected, written);
        for (int i = 0; i < Guard; i++) Assert.Equal(Sentinel, buffer[i]);
        for (int i = Guard + written; i < buffer.Length; i++) Assert.Equal(Sentinel, buffer[i]);
        var audio = buffer.AsSpan(Guard, written).ToArray();
        Assert.All(audio, v => Assert.True(float.IsFinite(v)));
        Assert.True(Nonclipped(audio) > 0, "PCM contains no nonzero unclipped samples");
        return audio;
    }

    static void Same(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(a[i]), BitConverter.SingleToInt32Bits(b[i]));
    }

    static string Hash(float[] audio) => Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(audio.AsSpan())));

    static int Nonclipped(float[] audio) => audio.Count(v => v != 0f && MathF.Abs(v) < 0.99f);

    static bool Aliased(ChotuStream stream) => Scratch(stream, "ffn") == Scratch(stream, "env");

    static void CheckWork(ChotuStream stream, int n, int f, bool aliased)
    {
        Assert.Equal(f, FrameCapacity(stream));
        Assert.Equal(aliased, Aliased(stream));
        Assert.Equal(OriginalCapacity(n, f) - (aliased ? Saved(f) : 0), WorkCapacity(stream));
    }

    [Theory]
    [InlineData(6, 32)]
    [InlineData(64, 32)]
    [InlineData(16, 256)]
    [InlineData(64, 256)]
    [InlineData(64, 512)]
    public void WorkArenaSharesFfnAndSpectralEnvelopePayload(int n, int f)
    {
        using var fixture = new Fixture();
        using var model = ChotuModel.Load(fixture.Path);
        using var stream = new ChotuStream(model, Voice(), n, f);
        long cap = WorkCapacity(stream), expected = OriginalCapacity(n, f) - Saved(f);
        bool aliased = Aliased(stream);
        report.WriteLine($"CAPACITY n={n} frames={f} requested={cap} expected={expected} aliased={aliased} savings={Saved(f)}");
        Assert.Equal(f, FrameCapacity(stream));
        Assert.Equal(expected, cap);
        Assert.True(aliased);
    }

    [Fact]
    public void ReusedScratchSurvivesGrowthShortTerminalResetAndRetry()
    {
        using var fixture = new Fixture();
        using var model = ChotuModel.Load(fixture.Path);
        float[] voice = Voice();
        using var tight = new ChotuStream(model, voice, 6, 32);
        using var clean = new ChotuStream(model, voice, 6, 32);
        using var roomy = new ChotuStream(model, voice, 6, 64);
        bool alias = Aliased(tight);
        CheckWork(tight, 6, 32, alias);
        CheckWork(clean, 6, 32, alias);
        CheckWork(roomy, 6, 64, alias);
        long initial = WorkCapacity(tight);
        var firstIds = new[] { 0, 1, 2, 3, 4, 0 };
        var ending = new[] { 3, 4, 0 };

        var a = Render(tight, firstIds, 3, exact: true, poison: true);
        var b = Render(clean, firstIds, 3, exact: true, poison: false);
        var ample = Render(roomy, firstIds, 3, exact: false, poison: false);
        Same(a, b);
        Same(a, ample);
        CheckWork(tight, 6, 64, alias);
        CheckWork(clean, 6, 64, alias);
        CheckWork(roomy, 6, 64, alias);
        long grown = WorkCapacity(tight);
        Assert.Equal(3L, tight.PhonemePosition);
        Assert.Equal(18L, tight.FramePosition);
        var c = Render(tight, ending, 3, exact: false, poison: true);
        var e = Render(clean, ending, 3, exact: false, poison: false);
        var ampleEnd = Render(roomy, ending, 3, exact: true, poison: false);
        Same(c, e);
        Same(c, ampleEnd);
        Assert.Equal(6L, tight.PhonemePosition);
        Assert.Equal(36L, tight.FramePosition);
        CheckWork(tight, 6, 64, alias);
        CheckWork(clean, 6, 64, alias);

        long beforeReset = WorkCapacity(tight);
        tight.Reset();
        clean.Reset();
        Assert.Equal(0L, tight.PhonemePosition);
        Assert.Equal(0L, tight.FramePosition);
        CheckWork(tight, 6, 64, alias);
        Poison(tight);
        Assert.Throws<ArgumentException>(() => tight.Step(new[] { 0 }, 1, Array.Empty<float>()));
        Assert.Throws<ArgumentException>(() => clean.Step(new[] { 0 }, 1, Array.Empty<float>()));
        Assert.Equal(0L, tight.PhonemePosition);
        Assert.Equal(0L, tight.FramePosition);
        using var fresh = new ChotuStream(model, voice, 6, 32);
        var shortReused = Render(tight, new[] { 0 }, 1, exact: true, poison: true);
        var shortClean = Render(clean, new[] { 0 }, 1, exact: true, poison: false);
        var shortFresh = Render(fresh, new[] { 0 }, 1, exact: false, poison: false);
        Same(shortReused, shortClean);
        Same(shortReused, shortFresh);
        Assert.Equal(1L, tight.PhonemePosition);
        Assert.Equal(6L, tight.FramePosition);
        Assert.Equal(beforeReset, WorkCapacity(tight));
        CheckWork(tight, 6, 64, alias);
        CheckWork(clean, 6, 64, alias);
        CheckWork(fresh, 6, 32, alias);
        report.WriteLine($"GROWTH n=6 initialFrames=32 initial={initial} grownFrames=64 grown={grown} retained={WorkCapacity(tight)} aliased={alias}");
        report.WriteLine($"PCM phase=first path={SpeechKernels.Path} samples={a.Length} nonclipped={Nonclipped(a)} poisoned={Hash(a)} pristine={Hash(b)} roomy={Hash(ample)}");
        report.WriteLine($"PCM phase=terminal path={SpeechKernels.Path} samples={c.Length} nonclipped={Nonclipped(c)} poisoned={Hash(c)} pristine={Hash(e)} roomy={Hash(ampleEnd)}");
        report.WriteLine($"PCM phase=short path={SpeechKernels.Path} samples={shortReused.Length} nonclipped={Nonclipped(shortReused)} poisoned={Hash(shortReused)} pristine={Hash(shortClean)} roomy={Hash(shortFresh)}");
    }
}

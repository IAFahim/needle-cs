using System;
using System.Collections.Generic;
using System.IO;

namespace Needle;

public sealed unsafe class ChotuModel : IDisposable
{
    internal const int Vocab = 179;
    internal const int PadId = 178;
    internal const int VoiceDim = 224;
    internal const int EncDim = 96;
    internal const int EncHeads = 4;
    internal const int EncHead = 24;
    internal const int EncWindow = 60;
    internal const int EncLook = 2;
    internal const int EncHidden = 192;
    internal const int DecDim = 160;
    internal const int DecHeads = 4;
    internal const int DecHead = 40;
    internal const int DecWindow = 122;
    internal const int DecLook = 4;
    internal const int DecHidden = 320;
    internal const int Loops = 4;
    internal const int Sinks = 2;
    internal const int SpkDim = 128;
    internal const int FilmHidden = 16;
    internal const int OutDim = 88;
    internal const int VocDim = 120;
    internal const int VocMid = 240;
    internal const int VocBlocks = 4;
    internal const int Kernel = 7;
    internal const int StemTaps = 5;
    internal const int StemHistory = 3;
    internal const int Mcep = 48;
    internal const int Bap = 5;
    internal const int Bins = 257;
    internal const int Fft = 512;
    internal const int Hop = 300;
    internal const int Tail = 212;
    internal const int NoiseBank = 64;
    internal const int CreakBank = 32;
    internal const int ConvHistory = 90;
    public const int SampleRate = 24000;

    internal struct Loop
    {
        public float* Embed;
        public float* SinkK;
        public float* SinkV;
    }

    internal struct Block
    {
        public float* Norm1W, Norm1B, QkvB, OutB, Norm2W, Norm2B, UpB, DownB;
        public float* Qkv, Out, Up, Down;
    }

    internal struct VocBlock
    {
        public float* Taps, TapB, NormW, NormB, Pw1, Pw1B, Pw2, Pw2B;
    }

    Arena arena;
    internal readonly Loop[] EncLoops = new Loop[Loops];
    internal readonly Loop[] DecLoops = new Loop[Loops];
    internal readonly VocBlock[] VocBlocksW = new VocBlock[VocBlocks];
    internal Block Enc;
    internal Block Dec;
    internal float* Embedding, EncFreqs, DecFreqs;
    internal float* Dur0, Dur0B, Dur2;
    internal float Dur2B;
    internal float* DecInToken, DecInFeat, DecInB, SpkProjW, SpkProjB, DecFilm0W, DecFilm0B, DecFilm2W, DecFilm2B;
    internal float* OutHead, OutHeadB, McepMean, McepStd;
    internal float Lf0Mean, Lf0Std, MinPhaseScale;
    internal float* Stem, StemB, StemNormW, StemNormB, VocFilm0W, VocFilm0B, VocFilm2W, VocFilm2B, OutNormW, OutNormB;
    internal float* Head0, Head0B, Head2, Head2B, Phi, BapMat, NoiseRe, NoiseIm, CreakRe, CreakIm, Window;

    public long WeightBytes { get; }

    ChotuModel(Dictionary<string, OnnxTensor> t)
    {
        long floats = 0;
        foreach (var v in t.Values) floats += v.Floats.Length * 2L + 4096;
        arena = new Arena((nuint)(floats * 4 + (1 << 20)));
        try
        {
            Build(t);
            WeightBytes = (long)(cursorUsed);
        }
        catch
        {
            arena.Free();
            throw;
        }
    }

    long cursorUsed;

    public static ChotuModel Load(string onnxPath) => new(OnnxTensors.ReadInitializers(onnxPath));

    static OnnxTensor Get(Dictionary<string, OnnxTensor> t, string name, params int[] shape)
    {
        if (!t.TryGetValue(name, out var tensor)) throw new InvalidDataException($"Chotu-TTS model is missing tensor {name}; use chotu_tts_v0_3_fp32.onnx from KingNish/Chotu-TTS-v0.3");
        var count = 1;
        foreach (var d in shape) count *= d;
        if (tensor.Floats.Length != count)
            throw new InvalidDataException($"tensor {name} has {tensor.Floats.Length} values, expected {count} ({string.Join("x", shape)}); this engine reads the v0.3 fp32 export");
        return tensor;
    }

    float* Copy(ReadOnlySpan<float> data)
    {
        var p = arena.TakeUncleared<float>((nuint)data.Length);
        data.CopyTo(new Span<float>(p, data.Length));
        cursorUsed += data.Length * 4L;
        return p;
    }

    float* Copy(Dictionary<string, OnnxTensor> t, string name, params int[] shape) => Copy(Get(t, name, shape).Floats);

    float* Packed(ReadOnlySpan<float> data, int k, int n)
    {
        var length = SpeechKernels.PackedLength(k, n);
        var p = arena.TakeUncleared<float>((nuint)length);
        SpeechKernels.Pack(data, k, n, p);
        cursorUsed += length * 4L;
        return p;
    }

    float* Packed(Dictionary<string, OnnxTensor> t, string name, int k, int n) => Packed(Get(t, name, k, n).Floats, k, n);

    float* Padded(ReadOnlySpan<float> data, int n)
    {
        var length = (n + SpeechKernels.Panel - 1) / SpeechKernels.Panel * SpeechKernels.Panel;
        var p = arena.Take<float>((nuint)length);
        data.CopyTo(new Span<float>(p, data.Length));
        cursorUsed += length * 4L;
        return p;
    }

    float* Padded(Dictionary<string, OnnxTensor> t, string name, int n) => Padded(Get(t, name, n).Floats, n);

    static float Scalar(Dictionary<string, OnnxTensor> t, string name)
    {
        if (!t.TryGetValue(name, out var v) || v.Floats.Length != 1) throw new InvalidDataException($"Chotu-TTS model is missing scalar {name}");
        return v.Floats[0];
    }

    void Build(Dictionary<string, OnnxTensor> t)
    {
        Embedding = Copy(t, "pred.emb.weight", Vocab, EncDim);
        EncFreqs = Copy(t, "/Constant_23_output_0", 1, EncHead / 2);
        DecFreqs = Copy(t, "/Constant_307_output_0", 1, DecHead / 2);
        string[] encEmb = { "onnx::Add_3408", "onnx::Add_3473", "onnx::Add_3522", "onnx::Add_3571" };
        string[] encSk = { "onnx::Expand_3434", "onnx::Expand_3487", "onnx::Expand_3536", "onnx::Expand_3585" };
        string[] encSv = { "onnx::Expand_3438", "onnx::Expand_3491", "onnx::Expand_3540", "onnx::Expand_3589" };
        string[] decEmb = { "onnx::Add_3634", "onnx::Add_3699", "onnx::Add_3748", "onnx::Add_3797" };
        string[] decSk = { "onnx::Expand_3660", "onnx::Expand_3713", "onnx::Expand_3762", "onnx::Expand_3811" };
        string[] decSv = { "onnx::Expand_3664", "onnx::Expand_3717", "onnx::Expand_3766", "onnx::Expand_3815" };
        for (var l = 0; l < Loops; l++)
        {
            EncLoops[l] = new Loop
            {
                Embed = Copy(t, encEmb[l], 1, 1, EncDim),
                SinkK = Copy(t, encSk[l], 1, EncHeads, Sinks, EncHead),
                SinkV = Copy(t, encSv[l], 1, EncHeads, Sinks, EncHead),
            };
            DecLoops[l] = new Loop
            {
                Embed = Copy(t, decEmb[l], 1, 1, DecDim),
                SinkK = Copy(t, decSk[l], 1, DecHeads, Sinks, DecHead),
                SinkV = Copy(t, decSv[l], 1, DecHeads, Sinks, DecHead),
            };
        }
        Enc = BuildBlock(t, "pred.encoder.", EncDim, EncHidden, "onnx::MatMul_3409", "onnx::MatMul_3448", "onnx::MatMul_3449", "onnx::MatMul_3458");
        Dec = BuildBlock(t, "pred.decoder.", DecDim, DecHidden, "onnx::MatMul_3635", "onnx::MatMul_3674", "onnx::MatMul_3675", "onnx::MatMul_3684");
        Dur0 = Packed(t, "onnx::MatMul_3620", EncDim, 32);
        Dur0B = Padded(t, "pred.dur_head.0.bias", 32);
        Dur2 = Copy(t, "onnx::MatMul_3621", 32, 1);
        Dur2B = Scalar(t, "pred.dur_head.2.bias");
        var decIn = Get(t, "onnx::MatMul_3632", EncDim + 6, DecDim).Floats;
        DecInToken = Packed(new ReadOnlySpan<float>(decIn, 0, EncDim * DecDim), EncDim, DecDim);
        DecInFeat = Copy(new ReadOnlySpan<float>(decIn, EncDim * DecDim, 6 * DecDim));
        DecInB = Copy(t, "pred.dec_in.bias", DecDim);
        SpkProjW = Copy(t, "pred.dec_spk_proj.weight", DecDim, SpkDim);
        SpkProjB = Copy(t, "pred.dec_spk_proj.bias", DecDim);
        DecFilm0W = Copy(t, "pred.dec_film.0.weight", FilmHidden, SpkDim);
        DecFilm0B = Copy(t, "pred.dec_film.0.bias", FilmHidden);
        DecFilm2W = Copy(t, "pred.dec_film.2.weight", Loops * 2 * DecDim, FilmHidden);
        DecFilm2B = Copy(t, "pred.dec_film.2.bias", Loops * 2 * DecDim);
        OutHead = Packed(t, "onnx::MatMul_3846", DecDim, OutDim);
        OutHeadB = Padded(t, "pred.out_head.bias", OutDim);
        McepMean = Copy(t, "pred.mcep_mean", Mcep);
        McepStd = Copy(t, "pred.mcep_std", Mcep);
        Lf0Mean = Scalar(t, "pred.lf0_mean");
        Lf0Std = Scalar(t, "pred.lf0_std");
        Stem = Packed(t, "onnx::MatMul_3916", StemTaps * OutDim, VocDim);
        StemB = Padded(t, "voc.stem.0.bias", VocDim);
        StemNormW = Copy(t, "voc.stem.1.weight", 1, 1, VocDim);
        StemNormB = Copy(t, "voc.stem.1.bias", 1, 1, VocDim);
        string[] pw1 = { "onnx::MatMul_3929", "onnx::MatMul_3941", "onnx::MatMul_3953", "onnx::MatMul_3965" };
        string[] pw2 = { "onnx::MatMul_3931", "onnx::MatMul_3943", "onnx::MatMul_3955", "onnx::MatMul_3967" };
        for (var b = 0; b < VocBlocks; b++)
        {
            var dw = Get(t, $"voc.blocks.{b}.dwconv.weight", VocDim, 1, Kernel).Floats;
            var taps = new float[Kernel * VocDim];
            for (var c = 0; c < VocDim; c++)
            for (var k = 0; k < Kernel; k++) taps[k * VocDim + c] = dw[c * Kernel + k];
            VocBlocksW[b] = new VocBlock
            {
                Taps = Copy(taps),
                TapB = Copy(t, $"voc.blocks.{b}.dwconv.bias", VocDim),
                NormW = Copy(t, $"voc.blocks.{b}.norm.weight", 1, VocDim, 1),
                NormB = Copy(t, $"voc.blocks.{b}.norm.bias", 1, VocDim, 1),
                Pw1 = Packed(t, pw1[b], VocDim, VocMid),
                Pw1B = Padded(t, $"voc.blocks.{b}.pw1.bias", VocMid),
                Pw2 = Packed(t, pw2[b], VocMid, VocDim),
                Pw2B = Padded(t, $"voc.blocks.{b}.pw2.bias", VocDim),
            };
        }
        VocFilm0W = Copy(t, "voc.voc_film.0.weight", FilmHidden, SpkDim);
        VocFilm0B = Copy(t, "voc.voc_film.0.bias", FilmHidden);
        VocFilm2W = Copy(t, "voc.voc_film.2.weight", VocBlocks * 2 * VocDim, FilmHidden);
        VocFilm2B = Copy(t, "voc.voc_film.2.bias", VocBlocks * 2 * VocDim);
        OutNormW = Copy(t, "voc.out_norm.weight", 1, 1, VocDim);
        OutNormB = Copy(t, "voc.out_norm.bias", 1, 1, VocDim);
        var head0 = Get(t, "onnx::MatMul_3969", VocDim, Mcep).Floats;
        var tilt = Get(t, "onnx::MatMul_3968", VocDim, 1).Floats;
        var h0 = new float[VocDim * (Mcep + 1)];
        for (var r = 0; r < VocDim; r++)
        {
            Array.Copy(head0, r * Mcep, h0, r * (Mcep + 1), Mcep);
            h0[r * (Mcep + 1) + Mcep] = tilt[r];
        }
        Head0 = Packed(h0, VocDim, Mcep + 1);
        var h0b = new float[Mcep + 1];
        Array.Copy(Get(t, "voc.head0.bias", Mcep).Floats, h0b, Mcep);
        h0b[Mcep] = Scalar(t, "voc.tilt_head.bias");
        Head0B = Padded(h0b, Mcep + 1);
        const int head2Width = 3 * Bins;
        var head2 = Get(t, "onnx::MatMul_3996", Mcep, head2Width).Floats;
        var creak = Get(t, "onnx::MatMul_3995", Mcep, 1).Floats;
        var h2 = new float[Mcep * (head2Width + 1)];
        for (var r = 0; r < Mcep; r++)
        {
            Array.Copy(head2, r * head2Width, h2, r * (head2Width + 1), head2Width);
            h2[r * (head2Width + 1) + head2Width] = creak[r];
        }
        Head2 = Packed(h2, Mcep, head2Width + 1);
        var h2b = new float[head2Width + 1];
        Array.Copy(Get(t, "voc.head2.bias", head2Width).Floats, h2b, head2Width);
        h2b[head2Width] = Scalar(t, "voc.creak_head.bias");
        Head2B = Padded(h2b, head2Width + 1);
        Phi = Packed(t, "voc.phi_fused", Mcep, 2 * Bins);
        BapMat = Copy(t, "voc.bap_mat", Bap, Bins);
        NoiseRe = Copy(t, "voc.noise_re", NoiseBank, Bins);
        NoiseIm = Copy(t, "voc.noise_im", NoiseBank, Bins);
        CreakRe = Copy(t, "voc.creak_re", CreakBank, Bins);
        CreakIm = Copy(t, "voc.creak_im", CreakBank, Bins);
        Window = Copy(t, "onnx::Mul_3979", 1, 1, Fft);
        MinPhaseScale = Scalar(t, "voc.min_phase_scale");
    }

    Block BuildBlock(Dictionary<string, OnnxTensor> t, string prefix, int dim, int hidden, string qkv, string output, string up, string down) => new()
    {
        Norm1W = Copy(t, prefix + "norm1.weight", dim),
        Norm1B = Copy(t, prefix + "norm1.bias", dim),
        Qkv = Packed(t, qkv, dim, 3 * dim),
        QkvB = Padded(t, prefix + "qkv.bias", 3 * dim),
        Out = Packed(t, output, dim, dim),
        OutB = Padded(t, prefix + "out_proj.bias", dim),
        Norm2W = Copy(t, prefix + "norm2.weight", dim),
        Norm2B = Copy(t, prefix + "norm2.bias", dim),
        Up = Packed(t, up, dim, 2 * hidden),
        UpB = Padded(t, prefix + "ffn.w_gate_up.bias", 2 * hidden),
        Down = Packed(t, down, hidden, dim),
        DownB = Padded(t, prefix + "ffn.w_down.bias", dim),
    };

    public void Dispose()
    {
        if (arena.Base != null) arena.Free();
        arena = default;
    }
}

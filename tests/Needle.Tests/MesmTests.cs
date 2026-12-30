using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class MesmTests
{
    static bool RequireMesm => Environment.GetEnvironmentVariable("NEEDLE_REQUIRE_MESM") == "1";

    static string? FindMesmV5Dir()
    {
        string? env = Environment.GetEnvironmentVariable("MESM_DIR");
        if (RequireMesm)
        {
            string configured = env ?? Path.Combine(Assets.Root, "ref/mesm");
            string dir = File.Exists(Path.Combine(configured, "models/v59_hq.pdn5")) ? configured : Path.Combine(configured, "web/v5");
            foreach (string relative in new[] { "models/v59_hq.pdn5", "models/v59_turbo.pdn5", "check.json", "frontend/us_neon.plx3", "engine/pdn_v5.mjs", "engine/pdn_v5.wasm", "engine/pdn_v5_r.wasm" })
                if (!File.Exists(Path.Combine(dir, relative)))
                    throw new InvalidOperationException($"Required Mesm v5.9 fixture is missing: {relative}");
            return dir;
        }
        string[] candidates =
        {
            env != null ? Path.Combine(env, "web/v5") : "",
            env ?? "",
            Path.Combine(Assets.Root, "ref/mesm/web/v5"),
            Path.Combine(Assets.Root, "ref/mesm"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local/share/mesm-tts/web/v5"),
        };
        foreach (var c in candidates)
            if (!string.IsNullOrEmpty(c) && File.Exists(Path.Combine(c, "models/v59_hq.pdn5")))
                return c;
        return null;
    }

    static byte[] BuildSyntheticPdn5(bool splitBytes)
    {
        var ms = new MemoryStream();
        var bw = new BinaryWriter(ms);
        bw.Write((byte)'P');
        bw.Write((byte)'D');
        bw.Write((byte)'N');
        bw.Write((byte)'5');
        bw.Write((ushort)0);
        bw.Write((ushort)(splitBytes ? 1 : 0));
        bw.Write((ushort)25);
        bw.Write((ushort)2);
        bw.Write((ushort)2);
        bw.Write((ushort)0);

        short[] icfg = new short[25];
        icfg[0] = 4;
        icfg[1] = 8;
        icfg[2] = 0;
        icfg[3] = 5;
        icfg[4] = 0;
        icfg[5] = 0;
        icfg[6] = 1;
        icfg[7] = 8;
        icfg[8] = 5;
        icfg[9] = 4;
        icfg[10] = 4;
        icfg[11] = 8;
        icfg[12] = 0;
        icfg[13] = 5;
        icfg[14] = 8;
        icfg[15] = 4;
        icfg[16] = 8;
        icfg[17] = 0;
        icfg[18] = 2;
        icfg[19] = 80;
        icfg[20] = 4;
        icfg[22] = 3;
        icfg[23] = 3;
        icfg[24] = 2;
        foreach (var v in icfg) bw.Write(v);
        bw.Write(200f);
        bw.Write(1e-5f);

        void WriteDesc(string name, byte dt, ushort r, ushort c, ushort g)
        {
            var nb = System.Text.Encoding.UTF8.GetBytes(name);
            bw.Write((byte)nb.Length);
            bw.Write(nb);
            bw.Write(dt);
            bw.Write(r);
            bw.Write(c);
            bw.Write(g);
        }

        WriteDesc("e.emb", 2, 2, 4, 4);
        WriteDesc("e.ln0.g", 1, 1, 4, 0);

        sbyte[] codes = { 1, -2, 3, -4, 5, -6, 7, -8 };
        foreach (var c in codes) bw.Write(c);

        ushort[] scales = { 0x3C00, 0x3800 };
        ushort[] f16s = { 0x3C00, 0x4000, 0x4200, 0x4400 };
        WriteU16Block(bw, scales, splitBytes);
        WriteU16Block(bw, f16s, splitBytes);
        bw.Flush();
        return ms.ToArray();
    }

    static void WriteU16Block(BinaryWriter bw, ushort[] values, bool split)
    {
        if (!split)
        {
            foreach (var v in values) bw.Write(v);
            return;
        }
        foreach (var v in values) bw.Write((byte)(v & 0xFF));
        foreach (var v in values) bw.Write((byte)(v >> 8));
    }

    [Fact]
    public void HalfToFloatDecodesZeroNormalsSubnormalsAndSpecials()
    {
        Assert.Equal(0f, MesmModel.F16ToF32(0x0000));
        Assert.Equal(1f, MesmModel.F16ToF32(0x3C00));
        Assert.Equal(-2f, MesmModel.F16ToF32(0xC000));
        Assert.Equal(0.5f, MesmModel.F16ToF32(0x3800));
        Assert.Equal(65504f, MesmModel.F16ToF32(0x7BFF));
        Assert.True(float.IsInfinity(MesmModel.F16ToF32(0x7C00)));
        Assert.True(float.IsNaN(MesmModel.F16ToF32(0x7E00)));
        Assert.True(MathF.Abs(MesmModel.F16ToF32(0x0001) - 5.96046448e-8f) < 1e-12f);
    }

    [Fact]
    public void Pdn5ParserValidatesHeaderAndRejectsMissingTensors()
    {
        byte[] bad = { 1, 2, 3, 4 };
        Assert.Throws<InvalidDataException>(() => MesmModel.Load(bad));
        byte[] unsplit = BuildSyntheticPdn5(false);
        byte[] split = BuildSyntheticPdn5(true);
        Assert.Throws<InvalidDataException>(() => MesmModel.Load(unsplit));
        Assert.Throws<InvalidDataException>(() => MesmModel.Load(split));
    }

    [Fact]
    public unsafe void QuantLinearGemmMatchesScalarReference()
    {
        var rng = new Random(42);
        var shapes = new[]
        {
            (1, 3, 1),
            (2, 17, 4),
            (3, 48, 7),
            (4, 64, 64),
            (5, 96, 128),
            (7, 112, 642),
            (48, 128, 64),
            (6, 227, 33),
            (9, 448, 19),
        };
        var acts = new[] { MesmAct.None, MesmAct.Gelu, MesmAct.LeakyRelu02, MesmAct.Sigmoid };
        foreach (var (m, k, n) in shapes)
        {
            int kPad = (k + 63) & ~63;
            var x = new float[m * k];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            var w = new sbyte[n * kPad];
            var wScale = new float[n];
            var wSum = new int[n];
            var bias = new float[n];
            for (int r = 0; r < n; r++)
            {
                int sum = 0;
                for (int c = 0; c < k; c++)
                {
                    sbyte q = (sbyte)rng.Next(-63, 64);
                    w[r * kPad + c] = q;
                    sum += q;
                }
                wSum[r] = sum;
                wScale[r] = (float)(rng.NextDouble() * 0.05 + 0.001);
                bias[r] = (float)(rng.NextDouble() * 2.0 - 1.0);
            }
            var qx = new byte[m * kPad];
            var xScale = new float[m];
            var xZp = new int[m];
            var y = new float[m * n];
            var init = new float[m * n];
            for (int i = 0; i < init.Length; i++) init[i] = (float)(rng.NextDouble() - 0.5);

            foreach (var act in acts)
            foreach (var acc in new[] { false, true })
            {
                Array.Copy(init, y, y.Length);
                fixed (float* px = x, pws = wScale, pb = bias, pxs = xScale, py = y)
                fixed (sbyte* pw = w)
                fixed (int* pwsSum = wSum, pxz = xZp)
                fixed (byte* pqx = qx)
                {
                    MesmKernels.QuantizeU8(px, k, m, k, kPad, pqx, pxs, pxz);
                    var lin = new MesmModel.QuantLinear
                    {
                        Rows = n,
                        Cols = k,
                        KPad = kPad,
                        Weights = pw,
                        Scales = pws,
                        RowSums = pwsSum,
                        Bias = pb,
                    };
                    MesmKernels.QuantLinearGemm(pqx, pxs, pxz, m, lin, py, n, act, acc);
                }
                for (int r = 0; r < m; r++)
                for (int c = 0; c < n; c++)
                {
                    int dot = 0;
                    for (int kk = 0; kk < k; kk++) dot += qx[r * kPad + kk] * w[c * kPad + kk];
                    float v = (dot - xZp[r] * wSum[c]) * (xScale[r] * wScale[c]) + bias[c];
                    v = MesmKernels.ApplyAct(v, act);
                    float expected = acc ? init[r * n + c] + v : v;
                    Assert.True(Math.Abs(expected - y[r * n + c]) < 1e-4f, $"{m}x{k}x{n} {act} acc={acc} ({r},{c}): {y[r * n + c]} vs {expected}");
                }
            }
        }
    }

    [Fact]
    public unsafe void RealFft300ScalarAndBatchMatchDftAndRoundTrip()
    {
        var rng = new Random(17);
        const int lanes = 16;
        var input = new float[lanes * MesmModel.FftSize];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var tbl = BuildFftTables(out var arena);
        try
        {
            var re = new float[MesmModel.Bins];
            var im = new float[MesmModel.Bins];
            var wr = new float[MesmModel.HalfFft];
            var wi = new float[MesmModel.HalfFft];
            var back = new float[MesmModel.FftSize];
            fixed (float* pi = input, pr = re, pim = im, pwr = wr, pwi = wi, pb = back)
            {
                MesmKernels.Forward300(tbl, pi, pr, pim, pwr, pwi);
                for (int k = 0; k < MesmModel.Bins; k++)
                {
                    double sr = 0, si = 0;
                    for (int n = 0; n < MesmModel.FftSize; n++)
                    {
                        double a = -2.0 * Math.PI * k * n / MesmModel.FftSize;
                        sr += input[n] * Math.Cos(a);
                        si += input[n] * Math.Sin(a);
                    }
                    Assert.True(Math.Abs(sr - re[k]) < 3e-4 && Math.Abs(si - im[k]) < 3e-4, $"bin {k}: ({re[k]}, {im[k]}) vs ({sr}, {si})");
                }
                MesmKernels.Inverse300(tbl, pr, pim, pb, pwr, pwi);
                for (int n = 0; n < MesmModel.FftSize; n++)
                    Assert.True(Math.Abs(input[n] - back[n]) < 2e-5f, $"sample {n}: {back[n]} vs {input[n]}");
            }

            var inSoa = new float[MesmModel.FftSize * lanes];
            for (int l = 0; l < lanes; l++)
                for (int n = 0; n < MesmModel.FftSize; n++)
                    inSoa[n * lanes + l] = input[l * MesmModel.FftSize + n];
            var reSoa = new float[MesmModel.Bins * lanes];
            var imSoa = new float[MesmModel.Bins * lanes];
            var outSoa = new float[MesmModel.FftSize * lanes];
            var wrSoa = new float[MesmModel.HalfFft * lanes];
            var wiSoa = new float[MesmModel.HalfFft * lanes];
            var srSoa = new float[MesmModel.HalfFft * lanes];
            var siSoa = new float[MesmModel.HalfFft * lanes];
            fixed (float* pin = inSoa, pr = reSoa, pim = imSoa, po = outSoa, pwr = wrSoa, pwi = wiSoa, psr = srSoa, psi = siSoa)
            {
                MesmKernels.Forward300Batch(tbl, pin, lanes, pr, pim, pwr, pwi, psr, psi);
                MesmKernels.Inverse300Batch(tbl, pr, pim, lanes, po, pwr, pwi, psr, psi);
            }
            for (int l = 0; l < lanes; l++)
                for (int n = 0; n < MesmModel.FftSize; n++)
                    Assert.True(Math.Abs(inSoa[n * lanes + l] - outSoa[n * lanes + l]) < 2e-5f, $"lane {l} sample {n}");
        }
        finally
        {
            arena.Free();
        }
    }

    static unsafe MesmModel.Fft300Tables BuildFftTables(out Arena arena)
    {
        arena = new Arena(1 << 16);
        var tbl = new MesmModel.Fft300Tables
        {
            Tw150Re = arena.TakeUncleared<float>(120),
            Tw150Im = arena.TakeUncleared<float>(120),
            Tw30Re = arena.TakeUncleared<float>(24),
            Tw30Im = arena.TakeUncleared<float>(24),
            SplitRe = arena.TakeUncleared<float>(MesmModel.Bins),
            SplitIm = arena.TakeUncleared<float>(MesmModel.Bins),
        };
        for (int k = 1; k < 5; k++)
        for (int n = 0; n < 30; n++)
        {
            double a = -2.0 * Math.PI * k * n / 150.0;
            int idx = (k - 1) * 30 + n;
            tbl.Tw150Re[idx] = (float)Math.Cos(a);
            tbl.Tw150Im[idx] = (float)Math.Sin(a);
        }
        for (int k = 1; k < 5; k++)
        for (int n = 0; n < 6; n++)
        {
            double a = -2.0 * Math.PI * k * n / 30.0;
            int idx = (k - 1) * 6 + n;
            tbl.Tw30Re[idx] = (float)Math.Cos(a);
            tbl.Tw30Im[idx] = (float)Math.Sin(a);
        }
        for (int k = 0; k < MesmModel.Bins; k++)
        {
            double a = -2.0 * Math.PI * k / MesmModel.FftSize;
            tbl.SplitRe[k] = (float)Math.Cos(a);
            tbl.SplitIm[k] = (float)Math.Sin(a);
        }
        return tbl;
    }

    [Fact]
    public void PinnedHqInstallationMatchesExplicitNativeVoice()
    {
        string? configured = Environment.GetEnvironmentVariable("MESM_DIR");
        string? dir = configured == null ? FindMesmV5Dir() :
            File.Exists(Path.Combine(configured, MesmPinnedInstallation.ModelRelativePath)) ? configured : Path.Combine(configured, "web/v5");
        if (dir == null || !File.Exists(Path.Combine(dir, MesmPinnedInstallation.ModelRelativePath)) ||
            !File.Exists(Path.Combine(dir, MesmPinnedInstallation.LexiconRelativePath)))
        {
            const string message = "Pinned Mesm HQ and PLX3 fixtures are required for this test.";
            if (configured != null || Environment.GetEnvironmentVariable("NEEDLE_REQUIRE_MESM") == "1") Assert.Fail(message);
            throw Xunit.Sdk.SkipException.ForSkip(message);
        }
        using var model = MesmModel.Load(Path.Combine(dir, MesmPinnedInstallation.ModelRelativePath));
        var lexicon = Plx3Lexicon.Load(Path.Combine(dir, MesmPinnedInstallation.LexiconRelativePath));
        using var direct = new MesmStream(model);
        using var pinned = MesmPinnedInstallation.OpenHq(Path.GetFullPath(dir));
        Assert.Equal("mesm-v5", pinned.EngineId);
        Assert.Equal("v59_hq", pinned.VoiceId);
        Assert.Equal("en-US", pinned.Locale);
        Assert.Equal(24000, pinned.SampleRate);
        const string text = "The quick brown fox jumps over the lazy dog near the river bank.";
        var exact = direct.Synthesize(MesmTokenizer.Encode(lexicon.Phonemize(text)));
        var installed = SpeechSynthesis.Speak(pinned, "mesm-v5", "en-US", "v59_hq", 24000, text, validateFinitePcm: true);
        Assert.Equal(100200, installed.Length);
        Assert.Equal(exact.Select(BitConverter.SingleToInt32Bits), installed.Select(BitConverter.SingleToInt32Bits));
        pinned.Dispose();
        Assert.Throws<ObjectDisposedException>(() => SpeechSynthesis.Speak(pinned, "mesm-v5", "en-US", "v59_hq", 24000, text));
    }

    [Fact]
    public void MesmTokenizerMatchesCheckJsonIds()
    {
        string? dir = FindMesmV5Dir();
        if (dir == null) return;
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "check.json")));
        var phonemes = doc.RootElement.GetProperty("phonemes").EnumerateArray().Select(e => e.GetString()!).ToArray();
        var expectedIds = doc.RootElement.GetProperty("ids").EnumerateArray().Select(a => a.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray();
        for (int i = 0; i < phonemes.Length; i++)
            Assert.Equal(expectedIds[i], MesmTokenizer.Encode(phonemes[i]));
    }

    [Fact]
    public void Plx3LexiconMatchesCheckJson()
    {
        string? dir = FindMesmV5Dir();
        if (dir == null) return;
        var lex = Plx3Lexicon.Load(Path.Combine(dir, "frontend/us_neon.plx3"));
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "check.json")));
        var texts = doc.RootElement.GetProperty("texts").EnumerateArray().Select(e => e.GetString()!).ToArray();
        var phonemes = doc.RootElement.GetProperty("phonemes").EnumerateArray().Select(e => e.GetString()!).ToArray();
        for (int i = 0; i < texts.Length; i++)
            Assert.Equal(phonemes[i], lex.Phonemize(texts[i]));
        foreach (var prop in doc.RootElement.GetProperty("words").EnumerateObject())
            Assert.Equal(prop.Value.GetString(), lex.Phonemize(prop.Name));
    }

    [Fact]
    public void AudioLengthRmsStreamParityAndBackendMatchReference()
    {
        string? dir = FindMesmV5Dir();
        if (dir == null) return;
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "check.json")));
        var texts = doc.RootElement.GetProperty("texts").EnumerateArray().Select(e => e.GetString()!).ToArray();
        var allIds = doc.RootElement.GetProperty("ids").EnumerateArray().Select(a => a.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray();
        var lex = Plx3Lexicon.Load(Path.Combine(dir, "frontend/us_neon.plx3"));

        foreach (var name in new[] { "v59_hq", "v59_turbo" })
        {
            using var model = MesmModel.Load(Path.Combine(dir, "models", name + ".pdn5"));
            using var stream = new MesmStream(model);
            var expected = doc.RootElement.GetProperty("models").GetProperty(name).EnumerateArray().ToArray();
            for (int i = 0; i < allIds.Length; i++)
            {
                int wantLen = expected[i].GetProperty("n").GetInt32();
                double wantRms = expected[i].GetProperty("rms").GetDouble();
                float[] synth = stream.Synthesize(allIds[i], 1f, 1);
                if (name == "v59_hq" && i == 0) Assert.Equal(wantLen, synth.Length);
                else Assert.True(Math.Abs(synth.Length - wantLen) <= 600, $"{name}[{i}] len={synth.Length} expected={wantLen}");
                double sq = 0;
                for (int s = 0; s < synth.Length; s++)
                {
                    Assert.True(float.IsFinite(synth[s]));
                    sq += (double)synth[s] * synth[s];
                }
                double rms = Math.Sqrt(sq / synth.Length);
                Assert.True(Math.Abs(rms - wantRms) < 0.005, $"{name}[{i}] rms={rms:F5} expected={wantRms:F5}");

                var collected = new List<float>(synth.Length);
                int count = stream.Stream(allIds[i], chunk => collected.AddRange(chunk.ToArray()), 1f, 1);
                Assert.Equal(synth.Length, count);
                Assert.Equal(synth, collected.ToArray());
            }

            using var backend = new MesmSpeechBackend(model, lex.Phonemize, name);
            float[] spoken = SpeechSynthesis.Speak(backend, "mesm-v5", "en-US", name, MesmModel.SampleRate, texts[0], validateFinitePcm: true);
            Assert.Equal(stream.Synthesize(allIds[0], 1f, 1), spoken);
            using var cts = new CancellationTokenSource();
            Assert.Throws<OperationCanceledException>(() =>
                SpeechSynthesis.Stream(backend, "mesm-v5", "en-US", name, MesmModel.SampleRate, texts[0], _ => cts.Cancel(), cts.Token));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ActiveMesmDisposalAndReentryAreRejected(bool publicBackend)
    {
        bool required = Environment.GetEnvironmentVariable("NEEDLE_REQUIRE_MESM_HQ") == "1";
        string? configured = Environment.GetEnvironmentVariable("MESM_DIR");
        string? dir = configured == null ? FindMesmV5Dir() :
            File.Exists(Path.Combine(configured, "web/v5/models/v59_hq.pdn5")) ? Path.Combine(configured, "web/v5") : configured;
        if (dir == null)
        {
            Assert.False(required, "Required Mesm HQ fixture was not installed.");
            return;
        }

        string modelPath = Path.Combine(dir, "models/v59_hq.pdn5");
        string checkPath = Path.Combine(dir, "check.json");
        Assert.True(File.Exists(modelPath) && File.Exists(checkPath), "Configured Mesm HQ fixture is incomplete.");
        if (required)
        {
            Assert.Equal("f8656f9cb331e641b0867854de3d38ec9430eacf8bfb1eac69e36dfc7bc28c89",
                Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(modelPath))).ToLowerInvariant());
            Assert.Equal("a24aae7d543dfd44800bd39bd3461ecf7b561922103a00dfdbe59e5208097870",
                Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(checkPath))).ToLowerInvariant());
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(checkPath));
        var root = doc.RootElement;
        int[] ids = root.GetProperty("ids")[0].EnumerateArray().Select(x => x.GetInt32()).ToArray();
        string text = root.GetProperty("texts")[0].GetString()!;
        string phonemes = root.GetProperty("phonemes")[0].GetString()!;
        Assert.Equal(ids, MesmTokenizer.Encode(phonemes));
        int expected = root.GetProperty("models").GetProperty("v59_hq")[0].GetProperty("n").GetInt32();

        using var model = MesmModel.Load(modelPath);
        if (publicBackend)
        {
            using var backend = new MesmSpeechBackend(model, _ => phonemes, ownsModel: true);
            Exercise(backend.Dispose,
                (sink, token) => SpeechSynthesis.Stream(backend, "mesm-v5", "en-US", "heart",
                    MesmModel.SampleRate, text, sink, token, validateFinitePcm: true),
                () => backend.Synthesize(text, _ => { }, CancellationToken.None));
        }
        else
        {
            using var stream = new MesmStream(model);
            Exercise(stream.Dispose, (sink, token) => stream.Stream(ids, sink, 1f, 1, token),
                () => stream.Synthesize(ids));
        }

        void Exercise(Action dispose, Func<AudioSink, CancellationToken, int> run, Action alternate)
        {
            var baseline = Capture();
            Assert.Equal(expected, baseline.Pcm.Length);
            Assert.True(baseline.Calls >= 2);

            var guarded = Capture(() =>
            {
                Assert.Throws<InvalidOperationException>(dispose);
                Assert.Throws<InvalidOperationException>(() => run(_ => { }, CancellationToken.None));
                Assert.Throws<InvalidOperationException>(alternate);
                Exception? external = null;
                var worker = new Thread(() =>
                {
                    try { dispose(); }
                    catch (Exception ex) { external = ex; }
                }) { IsBackground = true };
                worker.Start();
                Assert.True(worker.Join(TimeSpan.FromSeconds(5)));
                Assert.IsType<InvalidOperationException>(external);
            });
            Assert.Equal(baseline.Pcm, guarded.Pcm);
            Assert.Equal(baseline.Calls, guarded.Calls);

            using var cancelled = new CancellationTokenSource();
            Assert.Throws<OperationCanceledException>(() => run(_ => cancelled.Cancel(), cancelled.Token));
            var fault = new InvalidOperationException("Test sink fault");
            Assert.Same(fault, Assert.Throws<InvalidOperationException>(() => run(_ => throw fault, CancellationToken.None)));
            var recovered = Capture();
            Assert.Equal(baseline.Pcm, recovered.Pcm);
            Assert.Equal(baseline.Calls, recovered.Calls);
            dispose();
            dispose();
            Assert.Throws<ObjectDisposedException>(() => run(_ => { }, CancellationToken.None));

            (float[] Pcm, int Calls) Capture(Action? first = null)
            {
                var pcm = new List<float>();
                int calls = 0;
                int count = run(chunk =>
                {
                    if (calls++ == 0) first?.Invoke();
                    Assert.False(chunk.IsEmpty);
                    pcm.AddRange(chunk.ToArray());
                }, CancellationToken.None);
                Assert.Equal(count, pcm.Count);
                return (pcm.ToArray(), calls);
            }
        }
    }

    [Fact]
    public void WarmMesmSynthesisAllocatesZeroManagedBytes()
    {
        string? dir = FindMesmV5Dir();
        if (dir == null) return;
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "check.json")));
        int[] ids = doc.RootElement.GetProperty("ids")[0].EnumerateArray().Select(x => x.GetInt32()).ToArray();
        foreach (var name in new[] { "v59_hq", "v59_turbo" })
        {
            using var model = MesmModel.Load(Path.Combine(dir, "models", name + ".pdn5"));
            using var stream = new MesmStream(model);
            AudioSink noop = _ => { };
            for (int w = 0; w < 2; w++) stream.Stream(ids, noop, 1f, 1);
            long before = GC.GetAllocatedBytesForCurrentThread();
            int samples = stream.Stream(ids, noop, 1f, 1);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            Assert.True(samples > 0);
            Assert.Equal(0L, allocated);
        }
    }

    [Fact]
    public void StageParityAgainstPdnV5Wasm()
    {
        string? dir = FindMesmV5Dir();
        if (dir == null) return;
        string? nodeExe = FindNode();
        if (nodeExe == null) return;
        string wasmScript = @"
import fs from 'node:fs';
import { createV5Engine } from " + JsonSerializer.Serialize(new Uri(Path.Combine(dir, "engine/pdn_v5.mjs")).AbsoluteUri) + @";
const dir = process.argv[2];
const model = process.argv[3];
const ids = JSON.parse(process.argv[4]);
const eng = await createV5Engine(dir + '/models/' + model + '.pdn5', { relaxed: false, wasm: dir + '/engine/pdn_v5.wasm' });
const base = eng.debugRun(ids, null, 1.0, 1);
const zn = new Float32Array(base.S);
const r = eng.debugRun(ids, zn, 1.0, 1);
fs.writeFileSync(process.argv[5], Buffer.from(r.F0.buffer));
fs.writeFileSync(process.argv[6], Buffer.from(r.N.buffer));
fs.writeFileSync(process.argv[7], Buffer.from(r.wave.buffer));
";
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "check.json")));
        int[] ids = doc.RootElement.GetProperty("ids")[0].EnumerateArray().Select(x => x.GetInt32()).ToArray();
        string tmp = Path.Combine(Path.GetTempPath(), "mesm-parity-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            string scriptPath = Path.Combine(tmp, "run.mjs");
            File.WriteAllText(scriptPath, wasmScript);
            foreach (var name in new[] { "v59_hq", "v59_turbo" })
            {
                string f0Path = Path.Combine(tmp, name + ".f0");
                string nPath = Path.Combine(tmp, name + ".n");
                string wPath = Path.Combine(tmp, name + ".w");
                var psi = new ProcessStartInfo(nodeExe) { UseShellExecute = false, RedirectStandardError = true };
                psi.ArgumentList.Add(scriptPath);
                psi.ArgumentList.Add(dir);
                psi.ArgumentList.Add(name);
                psi.ArgumentList.Add(JsonSerializer.Serialize(ids));
                psi.ArgumentList.Add(f0Path);
                psi.ArgumentList.Add(nPath);
                psi.ArgumentList.Add(wPath);
                using var proc = Process.Start(psi)!;
                string err = proc.StandardError.ReadToEnd();
                proc.WaitForExit();
                Assert.True(proc.ExitCode == 0, err);

                float[] refF0 = ReadFloats(f0Path);
                float[] refN = ReadFloats(nPath);
                float[] refW = ReadFloats(wPath);
                using var model = MesmModel.Load(Path.Combine(dir, "models", name + ".pdn5"));
                using var stream = new MesmStream(model);
                stream.DebugRun(ids, new float[refW.Length], 1f, 1, out var f0, out var n, out _, out var wave);
                if (name == "v59_hq") Assert.Equal(refW.Length, wave.Length);
                else Assert.True(Math.Abs(refW.Length - wave.Length) <= 600, $"{name} wave len={wave.Length} ref={refW.Length}");
                double refRms = Rms(refW);
                double gotRms = Rms(wave);
                Assert.True(Math.Abs(refRms - gotRms) < 0.003, $"{name} rms={gotRms:F5} ref={refRms:F5}");

                if (refF0.Length == f0.Length)
                {
                    double f0Snr = Snr(refF0, f0, f0.Length);
                    double nSnr = Snr(refN, n, n.Length);
                    double envCorr = EnvelopeCorr(refW, wave, refW.Length, 480);
                    double envSnr = EnvelopeSnr(refW, wave, refW.Length, 480);
                    double stftCorr = StftLogMagCorr(refW, wave, refW.Length);
                    Assert.True(f0Snr >= 40.0, $"{name} F0 SNR={f0Snr:F2} dB");
                    Assert.True(nSnr >= 40.0, $"{name} N SNR={nSnr:F2} dB");
                    Assert.True(envCorr >= 0.98, $"{name} env corr={envCorr:F5}");
                    Assert.True(envSnr >= 20.0, $"{name} env SNR={envSnr:F2} dB");
                    Assert.True(stftCorr >= 0.95, $"{name} STFT log-mag corr={stftCorr:F5}");
                }
                else
                {
                    Assert.True(Math.Abs(refF0.Length - f0.Length) <= 2, $"{name} F0 len={f0.Length} ref={refF0.Length}");
                    int prefixFrames = Math.Min(80, Math.Min(refF0.Length, f0.Length));
                    int prefixSamples = Math.Min(24000, Math.Min(refW.Length, wave.Length));
                    double f0Snr = Snr(refF0, f0, prefixFrames);
                    double nSnr = Snr(refN, n, prefixFrames);
                    double envCorr = EnvelopeCorr(refW, wave, prefixSamples, 480);
                    Assert.True(f0Snr >= 35.0, $"{name} onset F0 SNR={f0Snr:F2} dB");
                    Assert.True(nSnr >= 35.0, $"{name} onset N SNR={nSnr:F2} dB");
                    Assert.True(envCorr >= 0.95, $"{name} onset env corr={envCorr:F5}");
                }
            }
        }
        finally
        {
            if (Directory.Exists(tmp)) Directory.Delete(tmp, true);
        }
    }

    static float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var arr = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, arr, 0, bytes.Length);
        return arr;
    }

    static double Rms(float[] x)
    {
        double sq = 0;
        for (int i = 0; i < x.Length; i++) sq += (double)x[i] * x[i];
        return Math.Sqrt(sq / x.Length);
    }

    static double Snr(float[] reference, float[] actual, int count)
    {
        double sig = 0, noise = 0;
        for (int i = 0; i < count; i++)
        {
            sig += (double)reference[i] * reference[i];
            double d = (double)reference[i] - actual[i];
            noise += d * d;
        }
        return 10.0 * Math.Log10(sig / Math.Max(noise, 1e-30));
    }

    static double[] FrameRms(float[] x, int count, int hop)
    {
        int frames = count / hop;
        var rms = new double[frames];
        for (int f = 0; f < frames; f++)
        {
            double sq = 0;
            int off = f * hop;
            for (int i = 0; i < hop; i++) sq += (double)x[off + i] * x[off + i];
            rms[f] = Math.Sqrt(sq / hop);
        }
        return rms;
    }

    static double PearsonCorr(double[] a, double[] b)
    {
        int n = a.Length;
        double ma = 0, mb = 0;
        for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
        ma /= n;
        mb /= n;
        double num = 0, da = 0, db = 0;
        for (int i = 0; i < n; i++)
        {
            double xa = a[i] - ma;
            double xb = b[i] - mb;
            num += xa * xb;
            da += xa * xa;
            db += xb * xb;
        }
        return num / Math.Sqrt(Math.Max(da * db, 1e-30));
    }

    static double EnvelopeCorr(float[] a, float[] b, int count, int hop) =>
        PearsonCorr(FrameRms(a, count, hop), FrameRms(b, count, hop));

    static double EnvelopeSnr(float[] reference, float[] actual, int count, int hop)
    {
        var ra = FrameRms(reference, count, hop);
        var rb = FrameRms(actual, count, hop);
        double sig = 0, noise = 0;
        for (int i = 0; i < ra.Length; i++)
        {
            sig += ra[i] * ra[i];
            double d = ra[i] - rb[i];
            noise += d * d;
        }
        return 10.0 * Math.Log10(sig / Math.Max(noise, 1e-30));
    }

    static unsafe double StftLogMagCorr(float[] a, float[] b, int count)
    {
        const int nfft = MesmModel.FftSize;
        const int hop = MesmModel.HopSize;
        int frames = (count - nfft) / hop;
        var tbl = BuildFftTables(out var arena);
        try
        {
            var win = new float[nfft];
            for (int i = 0; i < nfft; i++)
                win[i] = (float)(0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / nfft)));
            var la = new double[frames * MesmModel.Bins];
            var lb = new double[frames * MesmModel.Bins];
            var inBuf = new float[nfft];
            var re = new float[MesmModel.Bins];
            var im = new float[MesmModel.Bins];
            var wr = new float[MesmModel.HalfFft];
            var wi = new float[MesmModel.HalfFft];
            fixed (float* pi = inBuf, pr = re, pim = im, pwr = wr, pwi = wi)
            {
                for (int f = 0; f < frames; f++)
                {
                    int off = f * hop;
                    for (int i = 0; i < nfft; i++) inBuf[i] = a[off + i] * win[i];
                    MesmKernels.Forward300(tbl, pi, pr, pim, pwr, pwi);
                    int dst = f * MesmModel.Bins;
                    for (int k = 0; k < MesmModel.Bins; k++)
                        la[dst + k] = Math.Log(Math.Sqrt((double)re[k] * re[k] + (double)im[k] * im[k]) + 1e-3);
                    for (int i = 0; i < nfft; i++) inBuf[i] = b[off + i] * win[i];
                    MesmKernels.Forward300(tbl, pi, pr, pim, pwr, pwi);
                    for (int k = 0; k < MesmModel.Bins; k++)
                        lb[dst + k] = Math.Log(Math.Sqrt((double)re[k] * re[k] + (double)im[k] * im[k]) + 1e-3);
                }
            }
            return PearsonCorr(la, lb);
        }
        finally
        {
            arena.Free();
        }
    }

    static string? FindNode()
    {
        string mise = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local/share/mise/installs/node/26.13.1/bin/node");
        if (!RequireMesm && File.Exists(mise)) return mise;
        string? env = Environment.GetEnvironmentVariable("PATH");
        if (env != null)
            foreach (var d in env.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                string c = Path.Combine(d, OperatingSystem.IsWindows() ? "node.exe" : "node");
                if (File.Exists(c)) return c;
            }
        if (RequireMesm) throw new InvalidOperationException("Required Node.js runtime for Mesm parity was not installed.");
        return null;
    }
}

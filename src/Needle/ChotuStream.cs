using System;
using System.Runtime.CompilerServices;
#if NEEDLE_SIMD
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using static Needle.ChotuModel;

namespace Needle;

public sealed unsafe class ChotuStream : IDisposable
{
    const float TwoPi = 6.2831854820251465f;
    const float Omega = 0.0002617993741296232f;

    readonly ChotuModel m;
    readonly RealFft fft = new(Fft);
    readonly int maxTokens;
    Arena state;
    Arena work;
    int maxFrames;

    float* voiceStyle, speaker, decInBias, decNorm1W, decNorm1B, vocNormW, vocNormB;
    float* encK, encV, decK, decV, stemBuf, convHist;
    long encPos, decPos, noisePos;
    float phase;
    float* olaTail;

    float* x, h, qkv, att, ffn, vn, scores, ropeEnc, kPack, vPack;
    int* dur, ends;
    float* tokenProj, frames, frameH, ropeDec, outHead, feat, mcep, voc, vocTmp, vocIn, vocMid, head0, head2, env;
    float* excite, specRe, specIm, frameBuf;

    public int MaxTokens => maxTokens;
    public long PhonemePosition => encPos;
    public long FramePosition => decPos;

    public ChotuStream(ChotuModel model, ReadOnlySpan<float> voice, int maxTokens = 64, int initialFrames = 256)
    {
        if (maxTokens < 1) throw new ArgumentOutOfRangeException(nameof(maxTokens));
        m = model;
        this.maxTokens = maxTokens;
        state = new Arena(1 << 20);
        voiceStyle = state.Take<float>(VoiceDim);
        speaker = voiceStyle + EncDim;
        decInBias = state.Take<float>(DecDim);
        decNorm1W = state.Take<float>(Loops * DecDim);
        decNorm1B = state.Take<float>(Loops * DecDim);
        vocNormW = state.Take<float>(VocBlocks * VocDim);
        vocNormB = state.Take<float>(VocBlocks * VocDim);
        encK = state.Take<float>(Loops * EncHeads * EncWindow * EncHead);
        encV = state.Take<float>(Loops * EncHeads * EncWindow * EncHead);
        decK = state.Take<float>(Loops * DecHeads * DecWindow * DecHead);
        decV = state.Take<float>(Loops * DecHeads * DecWindow * DecHead);
        stemBuf = state.Take<float>(StemHistory * OutDim);
        convHist = state.Take<float>(ConvHistory * VocDim);
        olaTail = state.Take<float>(Tail);
        AllocateWork(Math.Max(initialFrames, 32));
        SetVoice(voice);
    }

    void AllocateWork(int frameCapacity)
    {
        if (work.Base != null) work.Free();
        maxFrames = frameCapacity;
        var n = maxTokens;
        var f = frameCapacity;
        var sizes = new long[]
        {
            n * EncDim, n * EncDim, Math.Max(n * 3 * EncDim, f * 3 * DecDim), Math.Max(n * EncDim, f * DecDim),
            Math.Max(n * 2 * EncHidden, f * 2 * DecHidden), Math.Max(n * EncDim, f * DecDim), 4 * KeysPad(Math.Max(n, f)),
            KeysPad(Math.Max(n, f)) * DecDim, 16,
            n * EncHead, f * DecHead, n, n, n * DecDim, f * DecDim, f * DecDim, f * OutDim, (f + StemHistory + 1) * OutDim,
            f * Mcep, f * VocDim, f * VocDim, (f + 48) * VocDim, f * VocMid, f * (Mcep + 1), f * (3 * Bins + 1), f * 2 * Bins,
            Fft, Bins, Bins, Fft,
        };
        long total = 0;
        foreach (var size in sizes) total += size * 4 + 128;
        work = new Arena((nuint)total);
        var i = 0;
        float* Next() => work.Take<float>((nuint)sizes[i++]);
        x = Next();
        h = Next();
        qkv = Next();
        att = Next();
        ffn = Next();
        vn = Next();
        scores = Next();
        kPack = Next();
        vPack = Next();
        ropeEnc = Next();
        ropeDec = Next();
        dur = (int*)Next();
        ends = (int*)Next();
        tokenProj = Next();
        frames = Next();
        frameH = Next();
        outHead = Next();
        feat = Next();
        mcep = Next();
        voc = Next();
        vocTmp = Next();
        vocIn = Next();
        vocMid = Next();
        head0 = Next();
        head2 = Next();
        env = Next();
        excite = Next();
        specRe = Next();
        specIm = Next();
        frameBuf = Next();
    }

    static int KeysPad(int rows) => (DecWindow + Sinks + rows + 15) / 16 * 16;

    public void SetVoice(ReadOnlySpan<float> voice)
    {
        if (voice.Length != VoiceDim) throw new ArgumentException($"a voice has {VoiceDim} values, got {voice.Length}");
        voice.CopyTo(new Span<float>(voiceStyle, VoiceDim));
        for (var o = 0; o < DecDim; o++)
        {
            var s = m.SpkProjB[o];
            for (var i = 0; i < SpkDim; i++) s += speaker[i] * m.SpkProjW[o * SpkDim + i];
            decInBias[o] = m.DecInB[o] + s;
        }
        float* hidden = stackalloc float[ChotuModel.FilmHidden];
        FilmHidden(m.DecFilm0W, m.DecFilm0B, hidden);
        for (var l = 0; l < Loops; l++)
            Film(hidden, m.DecFilm2W, m.DecFilm2B, l, DecDim, m.Dec.Norm1W, m.Dec.Norm1B, decNorm1W + l * DecDim, decNorm1B + l * DecDim);
        FilmHidden(m.VocFilm0W, m.VocFilm0B, hidden);
        for (var b = 0; b < VocBlocks; b++)
            Film(hidden, m.VocFilm2W, m.VocFilm2B, b, VocDim, m.VocBlocksW[b].NormW, m.VocBlocksW[b].NormB, vocNormW + b * VocDim, vocNormB + b * VocDim);
    }

    void FilmHidden(float* w0, float* b0, float* hidden)
    {
        for (var j = 0; j < ChotuModel.FilmHidden; j++)
        {
            var s = b0[j];
            for (var i = 0; i < SpkDim; i++) s += speaker[i] * w0[j * SpkDim + i];
            hidden[j] = s / (1f + MathF.Exp(-s));
        }
    }

    static void Film(float* hidden, float* w2, float* b2, int slot, int dim, float* normW, float* normB, float* outW, float* outB)
    {
        for (var c = 0; c < dim; c++)
        {
            var gi = slot * 2 * dim + c;
            var bi = (slot * 2 + 1) * dim + c;
            var g = b2[gi];
            var be = b2[bi];
            for (var j = 0; j < ChotuModel.FilmHidden; j++)
            {
                g += hidden[j] * w2[gi * ChotuModel.FilmHidden + j];
                be += hidden[j] * w2[bi * ChotuModel.FilmHidden + j];
            }
            outW[c] = normW[c] * (1f + g);
            outB[c] = normB[c] * (1f + g) + be;
        }
    }

    public void Reset()
    {
        var bytes = (nuint)(Loops * EncHeads * EncWindow * EncHead * 4);
        Mem.Clear(encK, bytes);
        Mem.Clear(encV, bytes);
        bytes = (nuint)(Loops * DecHeads * DecWindow * DecHead * 4);
        Mem.Clear(decK, bytes);
        Mem.Clear(decV, bytes);
        Mem.Clear(stemBuf, (nuint)(StemHistory * OutDim * 4));
        Mem.Clear(convHist, (nuint)(ConvHistory * VocDim * 4));
        Mem.Clear(olaTail, Tail * 4);
        encPos = decPos = noisePos = 0;
        phase = 0;
    }

    public static int MaxSamples(int commit) => commit * 90 * Hop;

    public int Step(ReadOnlySpan<int> phonemes, int commit, Span<float> audio)
    {
        var n = phonemes.Length;
        if (n < 1 || n > maxTokens) throw new ArgumentException($"a step takes 1 to {maxTokens} phonemes, got {n}");
        if (commit < 1 || commit > n) throw new ArgumentOutOfRangeException(nameof(commit));
        fixed (int* ids = phonemes)
        fixed (float* output = audio)
            return Run(ids, n, commit, output, audio.Length);
    }

    public static readonly double[] Stage = new double[4];
    public static readonly double[] Prof = new double[4];

    int Run(int* ids, int n, int commit, float* output, int capacity)
    {
        var t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        Encoder(ids, n, commit);
        var t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        var total = 0;
        for (var t = 0; t < n; t++)
        {
            total += dur[t];
            ends[t] = total;
        }
        var committed = ends[commit - 1];
        var needFrames = Math.Min(total, committed + 1 + DecLook * Loops);
        if (committed * Hop > capacity) throw new ArgumentException($"audio buffer holds {capacity} samples, this step makes {committed * Hop}");
        if (needFrames > maxFrames) AllocateWork(Math.Max(needFrames, maxFrames * 2));
        Decoder(n, total, committed, needFrames);
        var t2 = System.Diagnostics.Stopwatch.GetTimestamp();
        var featRows = Math.Min(total, committed + 1);
        Vocoder(committed, featRows > committed, output);
        var t3 = System.Diagnostics.Stopwatch.GetTimestamp();
        Stage[0] += t1 - t0; Stage[1] += t2 - t1; Stage[2] += t3 - t2;
        encPos += commit;
        decPos += committed;
        noisePos += committed;
        return committed * Hop;
    }

    void Rope(float* table, long pos0, int count, int half, float* freqs)
    {
        for (var t = 0; t < count; t++)
        {
            var p = (float)(pos0 + t);
            for (var i = 0; i < half; i++)
            {
                var a = p * freqs[i];
                table[t * 2 * half + i] = MathF.Cos(a);
                table[t * 2 * half + half + i] = MathF.Sin(a);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Rotate(float* v, float* table, int half)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (SpeechKernels.Path >= SpeechPath.Vector256)
        {
            for (; i + 8 <= half; i += 8)
            {
                var c = Avx.LoadVector256(table + i);
                var sn = Avx.LoadVector256(table + half + i);
                var a = Avx.LoadVector256(v + i);
                var b = Avx.LoadVector256(v + half + i);
                Avx.Store(v + i, a * c - b * sn);
                Avx.Store(v + half + i, b * c + a * sn);
            }
        }
        else if (SpeechKernels.Path == SpeechPath.Vector128)
        {
            for (; i + 4 <= half; i += 4)
            {
                var c = Vector128.Load(table + i);
                var sn = Vector128.Load(table + half + i);
                var a = Vector128.Load(v + i);
                var b = Vector128.Load(v + half + i);
                (a * c - b * sn).Store(v + i);
                (b * c + a * sn).Store(v + half + i);
            }
        }
#endif
        for (; i < half; i++)
        {
            var c = table[i];
            var s = table[half + i];
            var a = v[i];
            var b = v[half + i];
            v[i] = a * c - b * s;
            v[half + i] = b * c + a * s;
        }
    }

    void Encoder(int* ids, int n, int commit)
    {
        for (var t = 0; t < n; t++)
        {
            var id = Math.Min(Math.Max(ids[t], 0), PadId);
            SpeechKernels.Add(m.Embedding + id * EncDim, voiceStyle, x + t * EncDim, EncDim);
        }
        Rope(ropeEnc, encPos, n, EncHead / 2, m.EncFreqs);
        var b = m.Enc;
        for (var l = 0; l < Loops; l++)
        {
            var loop = m.EncLoops[l];
            for (var t = 0; t < n; t++)
            {
                SpeechKernels.Add(x + t * EncDim, loop.Embed, att + t * EncDim, EncDim);
                SpeechKernels.LayerNorm(att + t * EncDim, b.Norm1W, b.Norm1B, h + t * EncDim, EncDim);
            }
            SpeechKernels.Gemm(h, EncDim, n, EncDim, b.Qkv, b.QkvB, qkv, 3 * EncDim, 3 * EncDim, false);
            var ck = encK + l * EncHeads * EncWindow * EncHead;
            var cv = encV + l * EncHeads * EncWindow * EncHead;
            Attend(qkv, n, n, encPos, EncHeads, EncHead, EncWindow, EncLook, ropeEnc, ck, cv, loop.SinkK, loop.SinkV, att);
            SpeechKernels.Gemm(att, EncDim, n, EncDim, b.Out, b.OutB, x, EncDim, EncDim, true);
            for (var t = 0; t < n; t++) SpeechKernels.LayerNorm(x + t * EncDim, b.Norm2W, b.Norm2B, h + t * EncDim, EncDim);
            SpeechKernels.Gemm(h, EncDim, n, EncDim, b.Up, b.UpB, ffn, 2 * EncHidden, 2 * EncHidden, false);
            for (var t = 0; t < n; t++) SpeechKernels.SwiGlu(ffn + t * 2 * EncHidden, EncHidden, ffn + t * 2 * EncHidden);
            SpeechKernels.Gemm(ffn, 2 * EncHidden, n, EncHidden, b.Down, b.DownB, x, EncDim, EncDim, true);
            Commit(qkv, commit, EncHeads, EncHead, EncWindow, ck, cv);
        }
        SpeechKernels.Gemm(x, EncDim, n, EncDim, m.Dur0, m.Dur0B, h, EncDim, 32, false);
        for (var t = 0; t < n; t++)
        {
            SpeechKernels.Silu(h + t * EncDim, 32);
            var logd = SpeechKernels.Dot(h + t * EncDim, m.Dur2, 32) + m.Dur2B;
            var d = MathF.Round(MathF.Exp(Math.Min(Math.Max(logd, 0f), 4.5f)), MidpointRounding.ToEven);
            dur[t] = (int)Math.Max(d, 1f);
        }
    }

    void Attend(float* rows, int nIn, int nQ, long pos0, int heads, int hd, int window, int look, float* rope, float* cacheK, float* cacheV, float* sinkK, float* sinkV, float* output)
    {
        var dim = heads * hd;
        var stride = 3 * dim;
        var half = hd / 2;
        var ldn = (nIn + 7) & ~7;
        for (var t = 0; t < nIn; t++)
        {
            var row = rows + t * stride;
            for (var hh = 0; hh < heads; hh++)
            {
                var k = row + dim + hh * hd;
                Rotate(k, rope + t * hd, half);
                var kt = kPack + hh * hd * ldn + t;
                for (var d = 0; d < hd; d++) kt[d * ldn] = k[d];
                if (t < nQ)
                {
                    Rotate(row + hh * hd, rope + t * hd, half);
                    var v = row + 2 * dim + hh * hd;
                    var ss = SpeechKernels.Dot(v, v, hd);
                    var inv = 1f / MathF.Sqrt(Math.Max(ss, 1e-12f));
                    var dst = vn + t * dim + hh * hd;
                    for (var i = 0; i < hd; i++) dst[i] = 0f;
                    SpeechKernels.Axpy(inv, v, dst, hd);
                }
            }
        }
        var scale = hd == EncHead ? 0.20412415266036987f : hd == DecHead ? 0.15811388194561005f : 1f / MathF.Sqrt(hd);
        var filled = (int)Math.Min(pos0, window);
        var ld = Sinks + window + ldn;
        const int Group = 4;
        float** q = stackalloc float*[Group];
        float** sc = stackalloc float*[Group];
        for (var hh = 0; hh < heads; hh++)
        {
            var hkt = cacheK + hh * window * hd;
            var hv = cacheV + hh * window * hd;
            var nkt = kPack + hh * hd * ldn;
            var sk = sinkK + hh * Sinks * hd;
            var sv = sinkV + hh * Sinks * hd;
            for (var i0 = 0; i0 < nQ; i0 += Group)
            {
                var count = Math.Min(Group, nQ - i0);
                for (var r = 0; r < Group; r++)
                {
                    var i = i0 + Math.Min(r, count - 1);
                    q[r] = rows + i * stride + hh * hd;
                    sc[r] = scores + r * ld;
                }
                var cLo = Math.Max(i0 + 1, window - filled);
                if (cLo < window) SpeechKernels.ScoresT(q, hkt, window, hd, cLo, window, sc, Sinks);
                var nLo = Math.Max(0, i0 - window + 1);
                var nHi = Math.Min(nIn, i0 + count - 1 + look + 1);
                SpeechKernels.ScoresT(q, nkt, ldn, hd, nLo, nHi, sc, Sinks + window);
                for (var r = 0; r < count; r++)
                {
                    var i = i0 + r;
                    var s = sc[r];
                    s[0] = SpeechKernels.Dot(q[r], sk, hd);
                    s[1] = SpeechKernels.Dot(q[r], sk + hd, hd);
                    var cs = Math.Max(i + 1, window - filled);
                    var ns = Math.Max(0, i - window + 1);
                    var ne = Math.Min(nIn, i + look + 1);
                    var cache = s + Sinks;
                    var fresh = s + Sinks + window;
                    var max = Math.Max(s[0], s[1]) * scale;
                    max = Math.Max(max, SpeechKernels.ScaleMax(cache + cs, window - cs, scale));
                    max = Math.Max(max, SpeechKernels.ScaleMax(fresh + ns, ne - ns, scale));
                    s[0] = s[0] * scale;
                    s[1] = s[1] * scale;
                    var sum = SpeechKernels.ExpShiftSum(s, Sinks, max) + SpeechKernels.ExpShiftSum(cache + cs, window - cs, max) + SpeechKernels.ExpShiftSum(fresh + ns, ne - ns, max);
                    var inv = 1f / sum;
                    SpeechKernels.Scale(s, inv, Sinks);
                    SpeechKernels.Scale(cache + cs, inv, window - cs);
                    SpeechKernels.Scale(fresh + ns, inv, ne - ns);
                    for (var j = cLo; j < cs; j++) cache[j] = 0f;
                    for (var j = nLo; j < ns; j++) fresh[j] = 0f;
                    for (var j = ne; j < nHi; j++) fresh[j] = 0f;
                    var o = output + i * dim + hh * hd;
                    for (var d = 0; d < hd; d++) o[d] = s[0] * sv[d] + s[1] * sv[hd + d];
                }
                for (var r = 0; r < count; r += 2)
                {
                    var pair = r + 1 < count;
                    var o0 = output + (i0 + r) * dim + hh * hd;
                    var o1 = pair ? output + (i0 + r + 1) * dim + hh * hd : null;
                    var s0 = sc[r];
                    var s1 = pair ? sc[r + 1] : null;
                    if (cLo < window)
                        SpeechKernels.WeightedRows2(s0 + Sinks + cLo, s1 == null ? null : s1 + Sinks + cLo, hv + cLo * hd, window - cLo, hd, o0, o1, hd);
                    SpeechKernels.WeightedRows2(s0 + Sinks + window + nLo, s1 == null ? null : s1 + Sinks + window + nLo, rows + nLo * stride + 2 * dim + hh * hd, nHi - nLo, stride, o0, o1, hd);
                }
                for (var r = 0; r < count; r++)
                {
                    var o = output + (i0 + r) * dim + hh * hd;
                    var u = vn + (i0 + r) * dim + hh * hd;
                    SpeechKernels.Axpy(-SpeechKernels.Dot(o, u, hd), u, o, hd);
                }
            }
        }
    }

    static void Commit(float* rows, int commit, int heads, int hd, int window, float* cacheK, float* cacheV)
    {
        var dim = heads * hd;
        var stride = 3 * dim;
        var keep = Math.Max(0, window - commit);
        var take = Math.Min(commit, window);
        var first = commit - take;
        for (var hh = 0; hh < heads; hh++)
        {
            var hkt = cacheK + hh * window * hd;
            var hv = cacheV + hh * window * hd;
            if (keep > 0)
            {
                for (var d = 0; d < hd; d++) Buffer.MemoryCopy(hkt + d * window + window - keep, hkt + d * window, keep * 4, keep * 4);
                Buffer.MemoryCopy(hv + (window - keep) * hd, hv, keep * hd * 4, keep * hd * 4);
            }
            for (var t = 0; t < take; t++)
            {
                var src = rows + (first + t) * stride;
                var k = src + dim + hh * hd;
                for (var d = 0; d < hd; d++) hkt[d * window + keep + t] = k[d];
                Buffer.MemoryCopy(src + 2 * dim + hh * hd, hv + (keep + t) * hd, hd * 4, hd * 4);
            }
        }
    }

    void Decoder(int n, int total, int committed, int needFrames)
    {
        SpeechKernels.Gemm(x, EncDim, n, EncDim, m.DecInToken, null, tokenProj, DecDim, DecDim, false);
        var token = 0;
        float* fe = stackalloc float[6];
        for (var f = 0; f < needFrames; f++)
        {
            while (f >= ends[token]) token++;
            var d = dur[token];
            var off = f - (ends[token] - d);
            var df = (float)d;
            var of = (float)off;
            var rel = d > 1 ? of / Math.Max(df - 1f, 1f) : 0.5f;
            fe[0] = rel;
            fe[1] = rel * rel;
            fe[2] = Math.Min(of, 10f) / 10f;
            fe[3] = Math.Min(df - 1f - of, 10f) / 10f;
            fe[4] = MathF.Log(df);
            fe[5] = MathF.Tanh((float)(f + decPos) / 300f);
            var row = frames + f * DecDim;
            var tp = tokenProj + token * DecDim;
            for (var c = 0; c < DecDim; c++) row[c] = tp[c] + decInBias[c];
            for (var j = 0; j < 6; j++) SpeechKernels.Axpy(fe[j], m.DecInFeat + j * DecDim, row, DecDim);
        }
        Rope(ropeDec, decPos, needFrames, DecHead / 2, m.DecFreqs);
        var b = m.Dec;
        var nIn = needFrames;
        for (var l = 0; l < Loops; l++)
        {
            var nQ = Math.Min(total, committed + 1 + DecLook * (Loops - 1 - l));
            nQ = Math.Min(nQ, nIn);
            var loop = m.DecLoops[l];
            for (var t = 0; t < nIn; t++)
            {
                SpeechKernels.Add(frames + t * DecDim, loop.Embed, att + t * DecDim, DecDim);
                SpeechKernels.LayerNorm(att + t * DecDim, decNorm1W + l * DecDim, decNorm1B + l * DecDim, frameH + t * DecDim, DecDim);
            }
            SpeechKernels.Gemm(frameH, DecDim, nIn, DecDim, b.Qkv, b.QkvB, qkv, 3 * DecDim, 3 * DecDim, false);
            var ck = decK + l * DecHeads * DecWindow * DecHead;
            var cv = decV + l * DecHeads * DecWindow * DecHead;
            var ta = System.Diagnostics.Stopwatch.GetTimestamp();
            Attend(qkv, nIn, nQ, decPos, DecHeads, DecHead, DecWindow, DecLook, ropeDec, ck, cv, loop.SinkK, loop.SinkV, att);
            Stage[3] += System.Diagnostics.Stopwatch.GetTimestamp() - ta;
            SpeechKernels.Gemm(att, DecDim, nQ, DecDim, b.Out, b.OutB, frames, DecDim, DecDim, true);
            for (var t = 0; t < nQ; t++) SpeechKernels.LayerNorm(frames + t * DecDim, b.Norm2W, b.Norm2B, frameH + t * DecDim, DecDim);
            SpeechKernels.Gemm(frameH, DecDim, nQ, DecDim, b.Up, b.UpB, ffn, 2 * DecHidden, 2 * DecHidden, false);
            for (var t = 0; t < nQ; t++) SpeechKernels.SwiGlu(ffn + t * 2 * DecHidden, DecHidden, ffn + t * 2 * DecHidden);
            SpeechKernels.Gemm(ffn, 2 * DecHidden, nQ, DecHidden, b.Down, b.DownB, frames, DecDim, DecDim, true);
            Commit(qkv, committed, DecHeads, DecHead, DecWindow, ck, cv);
            nIn = nQ;
        }
        var rowsOut = Math.Min(total, committed + 1);
        SpeechKernels.Gemm(frames, DecDim, rowsOut, DecDim, m.OutHead, m.OutHeadB, outHead, OutDim, OutDim, false);
    }

    static float Sigmoid(float v) => 1f / (1f + MathF.Exp(-v));

    void Vocoder(int count, bool lookahead, float* output)
    {
        Buffer.MemoryCopy(stemBuf, feat, StemHistory * OutDim * 4, StemHistory * OutDim * 4);
        var rows = count + (lookahead ? 1 : 0);
        for (var f = 0; f < rows; f++)
        {
            var o = outHead + f * OutDim;
            var r = feat + (StemHistory + f) * OutDim;
            var lf0 = Math.Min(Math.Max(o[0] * m.Lf0Std + m.Lf0Mean, 3.85f), 6.2f);
            r[0] = (lf0 - 5.2f) * 2.5f;
            r[1] = Math.Min(Math.Max(Sigmoid(o[1]), 0f), 1f);
            var mc = mcep + f * Mcep;
            for (var c = 0; c < Mcep; c++)
            {
                var v = o[2 + c] * m.McepStd[c] + m.McepMean[c];
                if (f < count) mc[c] = v;
                r[2 + c] = v * 0.25f;
            }
            for (var c = 0; c < Bap; c++) r[2 + Mcep + c] = Sigmoid(o[2 + Mcep + c]) * 0.97f + 0.03f;
            for (var c = 2 + Mcep + Bap; c < OutDim; c++) r[c] = o[c];
        }
        if (!lookahead) Mem.Clear(feat + (StemHistory + count) * OutDim, OutDim * 4);
        Buffer.MemoryCopy(feat + count * OutDim, stemBuf, StemHistory * OutDim * 4, StemHistory * OutDim * 4);
        SpeechKernels.Gemm(feat, OutDim, count, StemTaps * OutDim, m.Stem, m.StemB, vocTmp, VocDim, VocDim, false);
        for (var f = 0; f < count; f++) SpeechKernels.LayerNorm(vocTmp + f * VocDim, m.StemNormW, m.StemNormB, voc + f * VocDim, VocDim);
        var histAt = 0;
        for (var b = 0; b < VocBlocks; b++)
        {
            var blk = m.VocBlocksW[b];
            var dil = 1 << b;
            var hist = 6 * dil;
            var stored = convHist + histAt * VocDim;
            Buffer.MemoryCopy(stored, vocIn, hist * VocDim * 4, hist * VocDim * 4);
            Buffer.MemoryCopy(voc, vocIn + hist * VocDim, count * VocDim * 4, count * VocDim * 4);
            for (var f = 0; f < count; f++)
            {
                var dst = vocTmp + f * VocDim;
                DepthwiseRow(vocIn + f * VocDim, dil, blk.Taps, blk.TapB, dst);
                SpeechKernels.LayerNorm(dst, vocNormW + b * VocDim, vocNormB + b * VocDim, dst, VocDim);
            }
            Buffer.MemoryCopy(vocIn + count * VocDim, stored, hist * VocDim * 4, hist * VocDim * 4);
            SpeechKernels.Gemm(vocTmp, VocDim, count, VocDim, blk.Pw1, blk.Pw1B, vocMid, VocMid, VocMid, false);
            SpeechKernels.Silu(vocMid, count * VocMid);
            SpeechKernels.Gemm(vocMid, VocMid, count, VocMid, blk.Pw2, blk.Pw2B, voc, VocDim, VocDim, true);
            histAt += hist;
        }
        for (var f = 0; f < count; f++) SpeechKernels.LayerNorm(voc + f * VocDim, m.OutNormW, m.OutNormB, vocTmp + f * VocDim, VocDim);
        SpeechKernels.Gemm(vocTmp, VocDim, count, VocDim, m.Head0, m.Head0B, head0, Mcep + 1, Mcep + 1, false);
        for (var f = 0; f < count; f++)
        {
            var g = head0 + f * (Mcep + 1);
            for (var c = 0; c < Mcep; c++) g[c] = g[c] * (VectorMath.Erf(g[c] / 1.4142135381698608f) + 1f) * 0.5f;
        }
        SpeechKernels.Gemm(head0, Mcep + 1, count, Mcep, m.Head2, m.Head2B, head2, 3 * Bins + 1, 3 * Bins + 1, false);
        SpeechKernels.Gemm(mcep, Mcep, count, Mcep, m.Phi, null, env, 2 * Bins, 2 * Bins, false);
        var running = 0f;
        for (var f = 0; f < count; f++)
        {
            var r = feat + (StemHistory + f) * OutDim;
            var lf0 = Math.Min(Math.Max(outHead[f * OutDim] * m.Lf0Std + m.Lf0Mean, 3.85f), 6.2f);
            var vuv = r[1];
            var tilt = Sigmoid(head0[f * (Mcep + 1) + Mcep] + 1.5f) * 0.435f + 0.55f;
            var creak = Sigmoid(head2[f * (3 * Bins + 1) + 3 * Bins]);
            var f0 = MathF.Exp(lf0);
            var w = f0 * Omega;
            var inc = w * 300f;
            inc -= MathF.Floor(inc / TwoPi) * TwoPi;
            var start = f == 0 ? phase : phase + running;
            running += inc;
            start -= MathF.Floor(start / TwoPi) * TwoPi;
            var q0 = System.Diagnostics.Stopwatch.GetTimestamp();
            Excitation(f0, w, start, tilt, vuv, excite);
            var q1 = System.Diagnostics.Stopwatch.GetTimestamp();
            fft.Forward(excite, specRe, specIm);
            var q2 = System.Diagnostics.Stopwatch.GetTimestamp();
            Spectrum(f, r, vuv, creak, specRe, specIm);
            var q3 = System.Diagnostics.Stopwatch.GetTimestamp();
            fft.Inverse(specRe, specIm, frameBuf);
            var q4 = System.Diagnostics.Stopwatch.GetTimestamp();
            Prof[0] += q1 - q0; Prof[1] += q2 - q1 + q4 - q3; Prof[2] += q3 - q2;
            var outFrame = output + f * Hop;
            for (var s = 0; s < Tail; s++) outFrame[s] = Math.Min(Math.Max(frameBuf[s] * m.Window[s] + olaTail[s], -0.99f), 0.99f);
            for (var s = Tail; s < Hop; s++) outFrame[s] = Math.Min(Math.Max(frameBuf[s] * m.Window[s], -0.99f), 0.99f);
            for (var s = 0; s < Tail; s++) olaTail[s] = frameBuf[Hop + s] * m.Window[Hop + s];
        }
        var cum = phase + running;
        phase = cum - MathF.Floor(cum / TwoPi) * TwoPi;
    }

    void DepthwiseRow(float* input, int dil, float* taps, float* bias, float* dst)
    {
        var c = 0;
#if NEEDLE_SIMD
        if (SpeechKernels.Path >= SpeechPath.Vector256)
        {
            for (; c + 8 <= VocDim; c += 8)
            {
                var acc = Avx.LoadVector256(bias + c);
                for (var k = 0; k < Kernel; k++) acc = Fma.MultiplyAdd(Avx.LoadVector256(input + k * dil * VocDim + c), Avx.LoadVector256(taps + k * VocDim + c), acc);
                Avx.Store(dst + c, acc);
            }
        }
        else if (SpeechKernels.Path == SpeechPath.Vector128)
        {
            for (; c + 4 <= VocDim; c += 4)
            {
                var acc = Vector128.Load(bias + c);
                for (var k = 0; k < Kernel; k++) acc += Vector128.Load(input + k * dil * VocDim + c) * Vector128.Load(taps + k * VocDim + c);
                acc.Store(dst + c);
            }
        }
#endif
        for (; c < VocDim; c++)
        {
            var acc = bias[c];
            for (var k = 0; k < Kernel; k++) acc += input[k * dil * VocDim + c] * taps[k * VocDim + c];
            dst[c] = acc;
        }
    }

    void Excitation(float f0, float w, float start, float a, float vuv, float* dst)
    {
        var n = MathF.Max(MathF.Floor(1f / f0 * 10800f), 1f);
        var aN = MathF.Pow(a, n);
        var a2 = a * a;
        var aN1 = aN * a;
        var aN2 = aN * a2;
        var den0 = a * 2f;
        var rms = MathF.Sqrt(a2 * 0.5f * (1f - aN * aN) / (1f - a2) + 1e-8f);
        var n1 = n + 1f;
        var s = 0;
#if NEEDLE_SIMD
        if (SpeechKernels.Path >= SpeechPath.Vector256)
        {
            var vw = Vector256.Create(w);
            var vstart = Vector256.Create(start);
            var vn = Vector256.Create(n);
            var vn1 = Vector256.Create(n1);
            var va = Vector256.Create(a);
            var va2 = Vector256.Create(a2);
            var vaN1 = Vector256.Create(aN1);
            var vaN2 = Vector256.Create(aN2);
            var vden0 = Vector256.Create(den0);
            var vrms = Vector256.Create(rms);
            var vvuv = Vector256.Create(vuv);
            var idx = Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f);
            var eight = Vector256.Create(8f);
            for (; s + 8 <= Fft; s += 8)
            {
                var arg = vstart + vw * idx;
                var c2 = VectorMath.Cos(arg);
                var c4 = VectorMath.Cos(vn * arg);
                var c3 = VectorMath.Cos(vn1 * arg);
                var num = va * c2 - va2 - vaN1 * c3 + vaN2 * c4;
                var den = Vector256<float>.One - vden0 * c2 + va2;
                Avx.Store(dst + s, num / den / vrms * (vvuv * Avx.LoadVector256(m.Window + s)));
                idx += eight;
            }
        }
        else if (SpeechKernels.Path == SpeechPath.Vector128)
        {
            var idx = Vector128.Create(0f, 1f, 2f, 3f);
            for (; s + 4 <= Fft; s += 4)
            {
                var arg = Vector128.Create(start) + Vector128.Create(w) * idx;
                var c2 = VectorMath.Cos(arg);
                var c4 = VectorMath.Cos(Vector128.Create(n) * arg);
                var c3 = VectorMath.Cos(Vector128.Create(n1) * arg);
                var num = Vector128.Create(a) * c2 - Vector128.Create(a2) - Vector128.Create(aN1) * c3 + Vector128.Create(aN2) * c4;
                var den = Vector128<float>.One - Vector128.Create(den0) * c2 + Vector128.Create(a2);
                (num / den / Vector128.Create(rms) * (Vector128.Create(vuv) * Vector128.Load(m.Window + s))).Store(dst + s);
                idx += Vector128.Create(4f);
            }
        }
#endif
        for (; s < Fft; s++)
        {
            var arg = start + w * s;
            var c2 = VectorMath.Cos(arg);
            var c4 = VectorMath.Cos(n * arg);
            var c3 = VectorMath.Cos(n1 * arg);
            var num = a * c2 - a2 - aN1 * c3 + aN2 * c4;
            var den = 1f - den0 * c2 + a2;
            dst[s] = num / den / rms * (vuv * m.Window[s]);
        }
    }

    void Spectrum(int f, float* r, float vuv, float creak, float* re, float* im)
    {
        var e = env + f * 2 * Bins;
        var h2 = head2 + f * (3 * Bins + 1);
        var c0 = mcep[f * Mcep];
        var gate = 1f / (1f + MathF.Exp(-((c0 - -9f) * 1.5f)));
        var bap = r + 2 + Mcep;
        var noise = (int)(((noisePos + f) * 7) % NoiseBank);
        var cidx = (int)(((noisePos + f) * 7) % CreakBank);
        var nr = m.NoiseRe + noise * Bins;
        var ni = m.NoiseIm + noise * Bins;
        var cr = m.CreakRe + cidx * Bins;
        var ci = m.CreakIm + cidx * Bins;
        var cw = creak * 0.15f * vuv;
        var k = 0;
#if NEEDLE_SIMD
        if (SpeechKernels.Path >= SpeechPath.Vector256)
        {
            var vgate = Vector256.Create(gate);
            var vmps = Vector256.Create(m.MinPhaseScale);
            var vvuv = Vector256.Create(vuv);
            var vcw = Vector256.Create(cw);
            var one = Vector256<float>.One;
            var lo12 = Vector256.Create(-12f);
            var hi6 = Vector256.Create(6f);
            var lo4 = Vector256.Create(-4f);
            var hi3 = Vector256.Create(3f);
            var lap = Vector256.Create(0.03f);
            var b0 = Vector256.Create(bap[0]);
            var b1 = Vector256.Create(bap[1]);
            var b2 = Vector256.Create(bap[2]);
            var b3 = Vector256.Create(bap[3]);
            var b4 = Vector256.Create(bap[4]);
            var bm = m.BapMat;
            for (; k + 8 <= Bins; k += 8)
            {
                var mag = VectorMath.Exp(Avx.Min(Avx.Max(Avx.LoadVector256(e + k), lo12), hi6)) * vgate;
                VectorMath.SinCos(Avx.LoadVector256(e + Bins + k) * vmps, out var sn, out var cs);
                var a = mag * (Avx.LoadVector256(h2 + k) + one);
                var bb = mag * Avx.LoadVector256(h2 + Bins + k);
                var hr = a * cs - bb * sn;
                var hi = a * sn + bb * cs;
                var ap = b0 * Avx.LoadVector256(bm + k) + b1 * Avx.LoadVector256(bm + Bins + k) + b2 * Avx.LoadVector256(bm + 2 * Bins + k)
                    + b3 * Avx.LoadVector256(bm + 3 * Bins + k) + b4 * Avx.LoadVector256(bm + 4 * Bins + k);
                ap = Avx.Min(Avx.Max(ap, lap), one);
                var nmag = mag * (one - vvuv * (one - ap)) * VectorMath.Exp(Avx.Min(Avx.Max(Avx.LoadVector256(h2 + 2 * Bins + k), lo4), hi3));
                var er = Avx.LoadVector256(re + k) + Avx.LoadVector256(cr + k) * vcw;
                var ei = Avx.LoadVector256(im + k) + Avx.LoadVector256(ci + k) * vcw;
                Avx.Store(re + k, er * hr - ei * hi + Avx.LoadVector256(nr + k) * nmag);
                Avx.Store(im + k, er * hi + ei * hr + Avx.LoadVector256(ni + k) * nmag);
            }
        }
        else if (SpeechKernels.Path == SpeechPath.Vector128)
        {
            var vgate = Vector128.Create(gate);
            var vmps = Vector128.Create(m.MinPhaseScale);
            var vvuv = Vector128.Create(vuv);
            var vcw = Vector128.Create(cw);
            var one = Vector128<float>.One;
            var b0 = Vector128.Create(bap[0]);
            var b1 = Vector128.Create(bap[1]);
            var b2 = Vector128.Create(bap[2]);
            var b3 = Vector128.Create(bap[3]);
            var b4 = Vector128.Create(bap[4]);
            var bm = m.BapMat;
            for (; k + 4 <= Bins; k += 4)
            {
                var mag = VectorMath.Exp(Vector128.Min(Vector128.Max(Vector128.Load(e + k), Vector128.Create(-12f)), Vector128.Create(6f))) * vgate;
                VectorMath.SinCos(Vector128.Load(e + Bins + k) * vmps, out var sn, out var cs);
                var a = mag * (Vector128.Load(h2 + k) + one);
                var bb = mag * Vector128.Load(h2 + Bins + k);
                var hr = a * cs - bb * sn;
                var hi = a * sn + bb * cs;
                var ap = b0 * Vector128.Load(bm + k) + b1 * Vector128.Load(bm + Bins + k) + b2 * Vector128.Load(bm + 2 * Bins + k)
                    + b3 * Vector128.Load(bm + 3 * Bins + k) + b4 * Vector128.Load(bm + 4 * Bins + k);
                ap = Vector128.Min(Vector128.Max(ap, Vector128.Create(0.03f)), one);
                var nmag = mag * (one - vvuv * (one - ap)) * VectorMath.Exp(Vector128.Min(Vector128.Max(Vector128.Load(h2 + 2 * Bins + k), Vector128.Create(-4f)), Vector128.Create(3f)));
                var er = Vector128.Load(re + k) + Vector128.Load(cr + k) * vcw;
                var ei = Vector128.Load(im + k) + Vector128.Load(ci + k) * vcw;
                (er * hr - ei * hi + Vector128.Load(nr + k) * nmag).Store(re + k);
                (er * hi + ei * hr + Vector128.Load(ni + k) * nmag).Store(im + k);
            }
        }
#endif
        for (; k < Bins; k++)
        {
            var mag = VectorMath.Exp(Math.Min(Math.Max(e[k], -12f), 6f)) * gate;
            var theta = e[Bins + k] * m.MinPhaseScale;
            VectorMath.SinCos(theta, out var sn, out var cs);
            var a = mag * (h2[k] + 1f);
            var bb = mag * h2[Bins + k];
            var hr = a * cs - bb * sn;
            var hi = a * sn + bb * cs;
            var ap = 0f;
            for (var j = 0; j < Bap; j++) ap += bap[j] * m.BapMat[j * Bins + k];
            ap = Math.Min(Math.Max(ap, 0.03f), 1f);
            var nmag = mag * (1f - vuv * (1f - ap)) * VectorMath.Exp(Math.Min(Math.Max(h2[2 * Bins + k], -4f), 3f));
            var er = re[k] + cr[k] * cw;
            var ei = im[k] + ci[k] * cw;
            re[k] = er * hr - ei * hi + nr[k] * nmag;
            im[k] = er * hi + ei * hr + ni[k] * nmag;
        }
    }

    public void Dispose()
    {
        if (work.Base != null) work.Free();
        if (state.Base != null) state.Free();
        work = default;
        state = default;
    }
}

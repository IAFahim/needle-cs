using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Runtime.CompilerServices;
using System.Threading;

namespace Needle;

public static class MesmTokenizer
{
    public static bool TryMap(char ch, out int id)
    {
        id = ch switch
        {
            '$' => 0,
            ';' => 1,
            ':' => 2,
            ',' => 3,
            '.' => 4,
            '!' => 5,
            '?' => 6,
            '\u2014' => 9,
            '\u2026' => 10,
            '"' => 11,
            '(' => 12,
            ')' => 13,
            '\u201c' => 14,
            '\u201d' => 15,
            ' ' => 16,
            '\u0303' => 17,
            '\u02a3' => 18,
            '\u02a5' => 19,
            '\u02a6' => 20,
            '\u02a8' => 21,
            '\u1d5d' => 22,
            '\uab67' => 23,
            'A' => 24,
            'I' => 25,
            'O' => 31,
            'Q' => 33,
            'S' => 35,
            'T' => 36,
            'W' => 39,
            'Y' => 41,
            '\u1d4a' => 42,
            'a' => 43,
            'b' => 44,
            'c' => 45,
            'd' => 46,
            'e' => 47,
            'f' => 48,
            'h' => 50,
            'i' => 51,
            'j' => 52,
            'k' => 53,
            'l' => 54,
            'm' => 55,
            'n' => 56,
            'o' => 57,
            'p' => 58,
            'q' => 59,
            'r' => 60,
            's' => 61,
            't' => 62,
            'u' => 63,
            'v' => 64,
            'w' => 65,
            'x' => 66,
            'y' => 67,
            'z' => 68,
            '\u0251' => 69,
            '\u0250' => 70,
            '\u0252' => 71,
            '\u00e6' => 72,
            '\u03b2' => 75,
            '\u0254' => 76,
            '\u0255' => 77,
            '\u00e7' => 78,
            '\u0256' => 80,
            '\u00f0' => 81,
            '\u02a4' => 82,
            '\u0259' => 83,
            '\u025a' => 85,
            '\u025b' => 86,
            '\u025c' => 87,
            '\u025f' => 90,
            '\u0261' => 92,
            '\u0265' => 99,
            '\u0268' => 101,
            '\u026a' => 102,
            '\u029d' => 103,
            '\u026f' => 110,
            '\u0270' => 111,
            '\u014b' => 112,
            '\u0273' => 113,
            '\u0272' => 114,
            '\u0274' => 115,
            '\u00f8' => 116,
            '\u0278' => 118,
            '\u03b8' => 119,
            '\u0153' => 120,
            '\u0279' => 123,
            '\u027e' => 125,
            '\u027b' => 126,
            '\u0281' => 128,
            '\u027d' => 129,
            '\u0282' => 130,
            '\u0283' => 131,
            '\u0288' => 132,
            '\u02a7' => 133,
            '\u028a' => 135,
            '\u028b' => 136,
            '\u028c' => 138,
            '\u0263' => 139,
            '\u0264' => 140,
            '\u03c7' => 142,
            '\u028e' => 143,
            '\u0292' => 147,
            '\u0294' => 148,
            '\u02c8' => 156,
            '\u02cc' => 157,
            '\u02d0' => 158,
            '\u02b0' => 162,
            '\u02b2' => 164,
            '\u2193' => 169,
            '\u2192' => 171,
            '\u2197' => 172,
            '\u2198' => 173,
            '\u1d7b' => 177,
            _ => -1,
        };
        return id >= 0;
    }

    public static int Encode(ReadOnlySpan<char> phonemes, Span<int> dst)
    {
        if (dst.Length < 2) throw new ArgumentException("Destination must hold at least start and end tokens.", nameof(dst));
        int n = 0;
        dst[n++] = 0;
        for (int i = 0; i < phonemes.Length; i++)
        {
            if (TryMap(phonemes[i], out int id))
            {
                if (n + 1 >= dst.Length) throw new ArgumentException("Destination buffer is too small for phoneme tokens.", nameof(dst));
                dst[n++] = id;
            }
        }
        dst[n++] = 0;
        return n;
    }

    public static int[] Encode(string phonemes)
    {
        if (phonemes == null) throw new ArgumentNullException(nameof(phonemes));
        var list = new List<int>(phonemes.Length + 2) { 0 };
        for (int i = 0; i < phonemes.Length; i++)
        {
            if (TryMap(phonemes[i], out int id)) list.Add(id);
        }
        list.Add(0);
        return list.ToArray();
    }
}

public sealed unsafe class MesmStream : IDisposable
{
    const float SqrtHalf = 0.7071067690849304f;
    const float DelayScale = 251.32742309570312f;
    const float NoiseDcScale = 0.16572816669940948f;
    const float NoiseAcScale = 0.1171875074505806f;

    readonly MesmModel m;
    Arena tokArena;
    Arena frameArena;
    Arena decArena;
    int capTokens;
    int capFrames40;
    int capStep80;
    int lifecycle;

    float* encX;
    float* encTmp;
    float* encNorm;
    float* encMid;
    float* raQkv;
    float* raAtt;
    float* raScores;
    float* raRopeCos;
    float* raRopeSin;
    float* emaState;
    float* durProb;
    int* dur;
    int* tokStarts;
    float* meanEnc;
    float* aTok;
    float* aresTok;
    float* fInTok;
    float* fInMean;
    byte* tokQ;
    float* tokQScale;
    int* tokQZp;

    float* fX;
    float* fTmp;
    float* fNorm;
    float* fMid;
    float* fOut4;
    float* f0All;
    float* nAll;
    float* f0_40;
    float* n_40;
    float* ph80;
    float* dph80;
    int* frameTok;
    byte* fQ;
    float* fQScale;
    int* fQZp;

    float* trIn;
    float* trNorm;
    float* trUp;
    float* trC1;
    float* trB0;
    float* trB1;
    float* trB2;
    float* hLayersBuf;
    int* doneH;
    int doneTr0;
    int doneTr1;
    int doneTr2;
    int layerStride80;
    float* hX;
    float* hTmp;
    float* hNorm;
    float* hMid;
    float* hOut;
    byte* decQ;
    float* decQScale;
    int* decQZp;
    float* excBuf;
    float* olaTail;
    float* stepWave;
    float* fftInSoa;
    float* fftReSoa;
    float* fftImSoa;
    float* fftWorkRe;
    float* fftWorkIm;
    float* fftScrRe;
    float* fftScrIm;
    float* fftOutSoa;
    float* znReSoa;
    float* znImSoa;
    float* frameIn1;
    float* frameRe1;
    float* frameIm1;
    float* frameWorkRe1;
    float* frameWorkIm1;
    float* frameOut1;
    float* noiseDc16;
    float* noiseAcRe16;
    float* noiseAcIm16;

    uint rng0;
    uint rng1;
    uint rng2;
    uint rng3;

    public MesmStream(MesmModel model, int initialTokens = 256, int initialFrames40 = 1024)
    {
        m = model ?? throw new ArgumentNullException(nameof(model));
        EnsureTokenCapacity(Math.Max(initialTokens, 64));
        EnsureFrameCapacity(Math.Max(initialFrames40, 128));
        EnsureDecodeCapacity(MesmModel.StepFrames + 48);
    }

    int MaxLinearCols()
    {
        int k = 64;
        void Check(in MesmModel.QuantLinear q) { if (q.KPad > k) k = q.KPad; }
        for (int b = 0; b < m.EncBlocks; b++) { Check(m.EncBlockWeights[b].Pw1); Check(m.EncBlockWeights[b].Pw2); }
        if (m.HasRa) { Check(m.EncRa.Qkv); Check(m.EncRa.Out); Check(m.EncRa.Pw1); Check(m.EncRa.Pw2); }
        Check(m.DurationBlock.Pw1); Check(m.DurationBlock.Pw2);
        Check(m.AcousticL1); Check(m.AcousticL2);
        for (int b = 0; b < m.FBlocks; b++) { Check(m.FBlockWeights[b].Pw1); Check(m.FBlockWeights[b].Pw2); }
        Check(m.FFn0.Pw1); Check(m.FFn0.Pw2); Check(m.FFn1.Pw1); Check(m.FFn1.Pw2);
        Check(m.TrAres);
        for (int b = 0; b < 3; b++) { Check(m.TrunkBlocks[b].C1); Check(m.TrunkBlocks[b].C2); Check(m.TrunkBlocks[b].Sc); }
        Check(m.HeadInp);
        for (int b = 0; b < m.HBlocks; b++) { Check(m.HeadBlockWeights[b].Pw1); Check(m.HeadBlockWeights[b].Pw2); }
        Check(m.HeadOut);
        return k;
    }

    void EnsureTokenCapacity(int tokens)
    {
        if (tokens <= capTokens) return;
        int n = Math.Max(tokens, capTokens * 2);
        if (n < 64) n = 64;
        if (tokArena.Base != null) tokArena.Free();
        int ed = m.EncDim;
        int eh = Math.Max(m.EncHidden, m.UHidden);
        if (m.HasRa && m.EncRa.Pw1.Rows > eh) eh = m.EncRa.Pw1.Rows;
        int aMid = m.AcousticL1.Rows;
        int aDim = m.AcousticL2.Rows;
        int aresDim = m.TrAres.Rows;
        int maxQCols = Math.Max(Math.Max(ed, eh), Math.Max(aMid, aDim));
        maxQCols = (maxQCols + 63) & ~63;
        int headDim = m.HasRa && m.RaHeads > 0 ? ed / m.RaHeads : 1;
        int halfHead = Math.Max(1, headDim / 2);

        long floats =
            (long)n * ed * 4 +
            (long)n * eh +
            (long)n * 3 * ed +
            (long)n * ed +
            (long)m.RaHeads * n * (2 * m.RaWin + 16) +
            (long)n * halfHead * 2 +
            ed +
            (long)n * m.MaxDur +
            (long)n * 2 +
            ed +
            (long)n * aDim +
            (long)n * aresDim +
            (long)n * m.FDim +
            m.FDim +
            (long)n * 2 +
            1024;
        long bytes = floats * 4L + (long)n * maxQCols + 8192;
        tokArena = new Arena((nuint)bytes);
        capTokens = n;

        encX = tokArena.TakeUncleared<float>((nuint)(n * ed));
        encTmp = tokArena.TakeUncleared<float>((nuint)(n * ed));
        encNorm = tokArena.TakeUncleared<float>((nuint)(n * ed));
        encMid = tokArena.TakeUncleared<float>((nuint)(n * Math.Max(eh, aMid)));
        raQkv = tokArena.TakeUncleared<float>((nuint)(n * 3 * ed));
        raAtt = tokArena.TakeUncleared<float>((nuint)(n * ed));
        raScores = tokArena.TakeUncleared<float>((nuint)(Math.Max(n, 2 * m.RaWin + 16)));
        raRopeCos = tokArena.TakeUncleared<float>((nuint)(n * halfHead));
        raRopeSin = tokArena.TakeUncleared<float>((nuint)(n * halfHead));
        emaState = tokArena.TakeUncleared<float>((nuint)ed);
        durProb = tokArena.TakeUncleared<float>((nuint)(n * m.MaxDur));
        dur = tokArena.TakeUncleared<int>((nuint)n);
        tokStarts = tokArena.TakeUncleared<int>((nuint)(n + 1));
        meanEnc = tokArena.TakeUncleared<float>((nuint)ed);
        aTok = tokArena.TakeUncleared<float>((nuint)(n * aDim));
        aresTok = tokArena.TakeUncleared<float>((nuint)(n * aresDim));
        fInTok = tokArena.TakeUncleared<float>((nuint)(n * m.FDim));
        fInMean = tokArena.TakeUncleared<float>((nuint)m.FDim);
        tokQ = tokArena.TakeUncleared<byte>((nuint)(n * maxQCols));
        tokQScale = tokArena.TakeUncleared<float>((nuint)n);
        tokQZp = tokArena.TakeUncleared<int>((nuint)n);
    }

    void EnsureFrameCapacity(int frames40)
    {
        if (frames40 <= capFrames40) return;
        int f = Math.Max(frames40, capFrames40 * 2);
        if (f < 128) f = 128;
        if (frameArena.Base != null) frameArena.Free();
        int f2 = f * 2;
        int fd = m.FDim;
        int fh = Math.Max(m.FHidden, m.FFnHidden);
        int qCols = (Math.Max(fd, fh) + 63) & ~63;
        int tr0Out = m.TrunkBlocks[0].OutCh;
        int tr1Out = m.TrunkBlocks[1].OutCh;
        int tr2Out = m.TrunkBlocks[2].OutCh;
        long floats =
            (long)f * fd * 3 +
            (long)f * fh +
            (long)f * 4 +
            (long)f2 * 4 +
            (long)f * 2 +
            f2 +
            (long)f * 2 +
            (long)f * tr0Out +
            (long)f * tr1Out +
            (long)f2 * tr2Out +
            (long)(m.HBlocks + 1) * f2 * m.HDim +
            (m.HBlocks + 1) +
            4096;
        long bytes = floats * 4L + (long)f * qCols + 8192;
        frameArena = new Arena((nuint)bytes);
        capFrames40 = f;
        layerStride80 = f2;

        fX = frameArena.TakeUncleared<float>((nuint)(f * fd));
        fTmp = frameArena.TakeUncleared<float>((nuint)(f * fd));
        fNorm = frameArena.TakeUncleared<float>((nuint)(f * fd));
        fMid = frameArena.TakeUncleared<float>((nuint)(f * fh));
        fOut4 = frameArena.TakeUncleared<float>((nuint)(f * 4));
        f0All = frameArena.TakeUncleared<float>((nuint)f2);
        nAll = frameArena.TakeUncleared<float>((nuint)f2);
        f0_40 = frameArena.TakeUncleared<float>((nuint)f);
        n_40 = frameArena.TakeUncleared<float>((nuint)f);
        ph80 = frameArena.TakeUncleared<float>((nuint)f2);
        dph80 = frameArena.TakeUncleared<float>((nuint)f2);
        frameTok = frameArena.TakeUncleared<int>((nuint)f);
        trB0 = frameArena.TakeUncleared<float>((nuint)(f * tr0Out));
        trB1 = frameArena.TakeUncleared<float>((nuint)(f * tr1Out));
        trB2 = frameArena.TakeUncleared<float>((nuint)(f2 * tr2Out));
        hLayersBuf = frameArena.TakeUncleared<float>((nuint)((m.HBlocks + 1) * f2 * m.HDim));
        doneH = frameArena.TakeUncleared<int>((nuint)(m.HBlocks + 1));
        fQ = frameArena.TakeUncleared<byte>((nuint)(f * qCols));
        fQScale = frameArena.TakeUncleared<float>((nuint)f);
        fQZp = frameArena.TakeUncleared<int>((nuint)f);
    }

    void EnsureDecodeCapacity(int max80)
    {
        if (max80 <= capStep80) return;
        if (decArena.Base != null) decArena.Free();
        int max40 = (max80 + 1) / 2 + 4;
        int maxTrInCh = Math.Max(m.TrunkBlocks[0].InCh, Math.Max(m.TrunkBlocks[1].InCh, m.TrunkBlocks[2].InCh));
        int tr0Out = m.TrunkBlocks[0].OutCh;
        int tr1Out = m.TrunkBlocks[1].OutCh;
        int tr2Out = m.TrunkBlocks[2].OutCh;
        int maxTrOut = Math.Max(tr0Out, Math.Max(tr1Out, tr2Out));
        int maxQCols = MaxLinearCols();
        const int lanes = 16;

        long floats =
            (long)max40 * maxTrInCh * 2 +
            (long)max80 * maxTrInCh +
            (long)max80 * maxTrOut +
            (long)max80 * m.HDim * 3 +
            (long)max80 * m.HHidden +
            (long)MesmModel.StepFrames * 2 * MesmModel.OutChannels +
            (long)max80 * 2 +
            (MesmModel.StepFrames * 2 + 2) * MesmModel.HopSize +
            MesmModel.HopSize +
            (MesmModel.StepFrames * 2 + 1) * MesmModel.HopSize +
            MesmModel.FftSize * lanes * 2 +
            MesmModel.Bins * lanes * 4 +
            MesmModel.HalfFft * lanes * 4 +
            MesmModel.FftSize * 2 +
            MesmModel.Bins * 2 +
            MesmModel.HalfFft * 2 +
            32 + 149 * 32 +
            4096;
        long bytes = floats * 4L + (long)max80 * maxQCols + 16384;
        decArena = new Arena((nuint)bytes);
        capStep80 = max80;

        trIn = decArena.TakeUncleared<float>((nuint)(max40 * maxTrInCh));
        trNorm = decArena.TakeUncleared<float>((nuint)(max40 * maxTrInCh));
        trUp = decArena.TakeUncleared<float>((nuint)(max80 * maxTrInCh));
        trC1 = decArena.TakeUncleared<float>((nuint)(max80 * maxTrOut));
        hX = decArena.TakeUncleared<float>((nuint)(max80 * m.HDim));
        hTmp = decArena.TakeUncleared<float>((nuint)(max80 * m.HDim));
        hNorm = decArena.TakeUncleared<float>((nuint)(max80 * m.HDim));
        hMid = decArena.TakeUncleared<float>((nuint)(max80 * m.HHidden));
        hOut = decArena.TakeUncleared<float>((nuint)(MesmModel.StepFrames * 2 * MesmModel.OutChannels));
        decQ = decArena.TakeUncleared<byte>((nuint)(max80 * maxQCols));
        decQScale = decArena.TakeUncleared<float>((nuint)max80);
        decQZp = decArena.TakeUncleared<int>((nuint)max80);
        excBuf = decArena.TakeUncleared<float>((nuint)((MesmModel.StepFrames * 2 + 2) * MesmModel.HopSize));
        olaTail = decArena.TakeUncleared<float>((nuint)MesmModel.HopSize);
        stepWave = decArena.TakeUncleared<float>((nuint)((MesmModel.StepFrames * 2 + 1) * MesmModel.HopSize));
        fftInSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.FftSize * lanes));
        fftOutSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.FftSize * lanes));
        fftReSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.Bins * lanes));
        fftImSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.Bins * lanes));
        znReSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.Bins * lanes));
        znImSoa = decArena.TakeUncleared<float>((nuint)(MesmModel.Bins * lanes));
        fftWorkRe = decArena.TakeUncleared<float>((nuint)(MesmModel.HalfFft * lanes));
        fftWorkIm = decArena.TakeUncleared<float>((nuint)(MesmModel.HalfFft * lanes));
        fftScrRe = decArena.TakeUncleared<float>((nuint)(MesmModel.HalfFft * lanes));
        fftScrIm = decArena.TakeUncleared<float>((nuint)(MesmModel.HalfFft * lanes));
        frameIn1 = decArena.TakeUncleared<float>((nuint)MesmModel.FftSize);
        frameOut1 = decArena.TakeUncleared<float>((nuint)MesmModel.FftSize);
        frameRe1 = decArena.TakeUncleared<float>((nuint)MesmModel.Bins);
        frameIm1 = decArena.TakeUncleared<float>((nuint)MesmModel.Bins);
        frameWorkRe1 = decArena.TakeUncleared<float>((nuint)MesmModel.HalfFft);
        frameWorkIm1 = decArena.TakeUncleared<float>((nuint)MesmModel.HalfFft);
        noiseDc16 = decArena.TakeUncleared<float>(32);
        noiseAcRe16 = decArena.TakeUncleared<float>(149 * 16);
        noiseAcIm16 = decArena.TakeUncleared<float>(149 * 16);
    }

    void SeedRng(uint seed)
    {
        uint s = seed == 0 ? 1u : seed;
        rng0 = Mix32(s);
        rng1 = Mix32(s + 0x9e3779b9u);
        rng2 = Mix32(s + 0x3c6ef372u);
        rng3 = Mix32(s + 0xda966d2bu);
        if ((rng0 | rng1 | rng2 | rng3) == 0) rng0 = 1u;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static uint Mix32(uint z)
    {
        z += 0x9e3779b9u;
        z = (z ^ (z >> 16)) * 0x85ebca6bu;
        z = (z ^ (z >> 13)) * 0xc2b2ae35u;
        return z ^ (z >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    uint NextU32()
    {
        uint r = rng0 + rng3;
        uint t = rng1 << 9;
        rng2 ^= rng0;
        rng3 ^= rng1;
        rng1 ^= rng2;
        rng0 ^= rng3;
        rng2 ^= t;
        rng3 = (rng3 << 11) | (rng3 >> 21);
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    float NextTriangularNoise()
    {
        uint r = NextU32();
        return ((int)(r & 0xFFu) + (int)((r >> 8) & 0xFFu) - 255);
    }

    int RunTextStage(ReadOnlySpan<int> ids, float speed)
    {
        int n = ids.Length;
        if (n < 1) throw new ArgumentException("Expected at least one token id.", nameof(ids));
        if (!(speed > 0f) || float.IsInfinity(speed) || float.IsNaN(speed))
            throw new ArgumentOutOfRangeException(nameof(speed));

        EnsureTokenCapacity(n);
        int ed = m.EncDim;
        for (int t = 0; t < n; t++)
        {
            int id = ids[t];
            if ((uint)id >= (uint)m.Vocab) id = 0;
            Buffer.MemoryCopy(m.Emb + id * ed, encX + t * ed, ed * 4, ed * 4);
        }
        MesmKernels.LayerNorm(encX, n, m.EncLn0, m.Eps, encX);

        for (int b = 0; b < m.EncBlocks; b++)
            RunConvNeXt(ref m.EncBlockWeights[b], encX, n, encTmp, encNorm, encMid, tokQ, tokQScale, tokQZp, emaState);

        if (m.HasRa)
        {
            int heads = m.RaHeads;
            int headDim = ed / heads;
            int halfHead = headDim / 2;
            for (int t = 0; t < n; t++)
            {
                for (int j = 0; j < halfHead; j++)
                {
                    float ang = t * m.RopeInvFreq[j];
                    VectorMath.SinCos(ang, out raRopeSin[t * halfHead + j], out raRopeCos[t * halfHead + j]);
                }
            }
            int halfWin = m.RaWin > 0 ? m.RaWin / 2 : n;
            float invSqrtD = 1f / MathF.Sqrt(headDim);
            for (int layer = 0; layer < m.RaLayers; layer++)
            {
                MesmKernels.LayerNorm(encX, n, m.EncRa.Ln1, m.Eps, encNorm);
                MesmKernels.QuantizeU8(encNorm, ed, n, ed, m.EncRa.Qkv.KPad, tokQ, tokQScale, tokQZp);
                MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.EncRa.Qkv, raQkv, 3 * ed, MesmAct.None, false);

                for (int t = 0; t < n; t++)
                {
                    float* qRow = raQkv + t * 3 * ed;
                    float* kRow = qRow + ed;
                    float* rc = raRopeCos + t * halfHead;
                    float* rs = raRopeSin + t * halfHead;
                    for (int h = 0; h < heads; h++)
                    {
                        float* qh = qRow + h * headDim;
                        float* kh = kRow + h * headDim;
                        for (int j = 0; j < halfHead; j++)
                        {
                            float c = rc[j], s = rs[j];
                            float q0 = qh[2 * j], q1 = qh[2 * j + 1];
                            qh[2 * j] = q0 * c - q1 * s;
                            qh[2 * j + 1] = q0 * s + q1 * c;
                            float k0 = kh[2 * j], k1 = kh[2 * j + 1];
                            kh[2 * j] = k0 * c - k1 * s;
                            kh[2 * j + 1] = k0 * s + k1 * c;
                        }
                    }
                }

                for (int i = 0; i < n; i++)
                {
                    int j0 = m.RaWin > 0 ? Math.Max(0, i - halfWin) : 0;
                    int j1 = m.RaWin > 0 ? Math.Min(n, i + halfWin + 1) : n;
                    int wLen = j1 - j0;
                    float* qBase = raQkv + i * 3 * ed;
                    float* outBase = raAtt + i * ed;
                    for (int h = 0; h < heads; h++)
                    {
                        float* qh = qBase + h * headDim;
                        float maxScore = float.NegativeInfinity;
                        for (int j = j0; j < j1; j++)
                        {
                            float* kh = raQkv + j * 3 * ed + ed + h * headDim;
                            float sc = MesmKernels.Dot(qh, kh, headDim) * invSqrtD;
                            raScores[j - j0] = sc;
                            if (sc > maxScore) maxScore = sc;
                        }
                        float sum = MesmKernels.SoftmaxInPlace(raScores, wLen, maxScore);
                        float invSum = 1f / sum;
                        float* oh = outBase + h * headDim;
                        Mem.Clear((byte*)oh, (nuint)(headDim * 4));
                        for (int idx = 0; idx < wLen; idx++)
                        {
                            float wt = raScores[idx] * invSum;
                            float* vh = raQkv + (j0 + idx) * 3 * ed + 2 * ed + h * headDim;
                            MesmKernels.Axpy(oh, vh, wt, headDim);
                        }
                    }
                }

                MesmKernels.QuantizeU8(raAtt, ed, n, ed, m.EncRa.Out.KPad, tokQ, tokQScale, tokQZp);
                MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.EncRa.Out, encX, ed, MesmAct.None, true);

                MesmKernels.LayerNorm(encX, n, m.EncRa.Ln2, m.Eps, encNorm);
                MesmKernels.QuantizeU8(encNorm, ed, n, ed, m.EncRa.Pw1.KPad, tokQ, tokQScale, tokQZp);
                MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.EncRa.Pw1, encMid, m.EncRa.Pw1.Rows, MesmAct.Gelu, false);
                MesmKernels.QuantizeU8(encMid, m.EncRa.Pw1.Rows, n, m.EncRa.Pw1.Rows, m.EncRa.Pw2.KPad, tokQ, tokQScale, tokQZp);
                MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.EncRa.Pw2, encX, ed, MesmAct.None, true);
            }
        }

        MesmKernels.LayerNorm(encX, n, m.EncNorm, m.Eps, encX);

        Buffer.MemoryCopy(encX, encTmp, (long)n * ed * 4, (long)n * ed * 4);
        RunConvNeXt(ref m.DurationBlock, encTmp, n, raAtt, encNorm, encMid, tokQ, tokQScale, tokQZp, null);
        MesmKernels.FloatLinearGemm(encTmp, ed, n, m.DurationProj, durProb, m.MaxDur, MesmAct.Sigmoid);

        int total40 = 0;
        for (int t = 0; t < n; t++)
        {
            float sum = 0f;
            float* pr = durProb + t * m.MaxDur;
            for (int k = 0; k < m.MaxDur; k++) sum += pr[k];
            int d = (int)Math.Round(sum / speed, MidpointRounding.ToEven);
            if (d < 1) d = 1;
            tokStarts[t] = total40;
            dur[t] = d;
            total40 += d;
        }
        tokStarts[n] = total40;

        int aMid = m.AcousticL1.Rows;
        int aDim = m.AcousticL2.Rows;
        int aresDim = m.TrAres.Rows;
        MesmKernels.QuantizeU8(encX, ed, n, ed, m.AcousticL1.KPad, tokQ, tokQScale, tokQZp);
        MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.AcousticL1, encMid, aMid, MesmAct.Gelu, false);
        MesmKernels.QuantizeU8(encMid, aMid, n, aMid, m.AcousticL2.KPad, tokQ, tokQScale, tokQZp);
        MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.AcousticL2, aTok, aDim, MesmAct.None, false);
        MesmKernels.QuantizeU8(aTok, aDim, n, aDim, m.TrAres.KPad, tokQ, tokQScale, tokQZp);
        MesmKernels.QuantLinearGemm(tokQ, tokQScale, tokQZp, n, m.TrAres, aresTok, aresDim, MesmAct.None, false);

        for (int c = 0; c < ed; c++) meanEnc[c] = 0f;
        for (int t = 0; t < n; t++)
        {
            float* row = encX + t * ed;
            for (int c = 0; c < ed; c++) meanEnc[c] += row[c];
        }
        float invN = 1f / n;
        for (int c = 0; c < ed; c++) meanEnc[c] *= invN;

        int fd = m.FDim;
        for (int r = 0; r < fd; r++)
            fInMean[r] = m.FInB[r] + MesmKernels.Dot(meanEnc, m.FInMeanW + r * ed, ed);
        for (int t = 0; t < n; t++)
        {
            float* xr = encX + t * ed;
            float* dst = fInTok + t * fd;
            for (int r = 0; r < fd; r++)
                dst[r] = fInMean[r] + MesmKernels.Dot(xr, m.FInTokW + r * ed, ed);
        }

        EnsureFrameCapacity(total40);
        int fi = 0;
        for (int t = 0; t < n; t++)
        {
            int d = dur[t];
            float* baseRow = fInTok + t * fd;
            float p2 = MathF.Log(d + 1f);
            for (int k = 0; k < d; k++, fi++)
            {
                frameTok[fi] = t;
                float p0 = d == 1 ? 0.5f : (float)k / (d - 1);
                float p1 = d == 1 ? 0f : 0.1f * k;
                float* dst = fX + fi * fd;
                for (int r = 0; r < fd; r++)
                {
                    float* wp = m.FInPosW + r * 3;
                    dst[r] = baseRow[r] + p0 * wp[0] + p1 * wp[1] + p2 * wp[2];
                }
            }
        }

        for (int b = 0; b < m.FBlocks; b++)
            RunConvNeXt(ref m.FBlockWeights[b], fX, total40, fTmp, fNorm, fMid, fQ, fQScale, fQZp, null);
        RunConvNeXt(ref m.FFn0, fX, total40, fTmp, fNorm, fMid, fQ, fQScale, fQZp, null);
        RunConvNeXt(ref m.FFn1, fX, total40, fTmp, fNorm, fMid, fQ, fQScale, fQZp, null);
        MesmKernels.LayerNorm(fX, total40, m.FFnNorm, m.Eps, fNorm);
        MesmKernels.FloatLinearGemm(fNorm, fd, total40, m.FFnProj, fOut4, 4, MesmAct.None);

        int f2 = total40 * 2;
        for (int t = 0; t < total40; t++)
        {
            float* o = fOut4 + t * 4;
            f0All[2 * t] = o[0];
            f0All[2 * t + 1] = o[1];
            nAll[2 * t] = o[2];
            nAll[2 * t + 1] = o[3];
        }

        for (int t = 0; t < total40; t++)
        {
            int i0 = 2 * t - 1;
            int i1 = 2 * t;
            int i2 = 2 * t + 1;
            float fv0 = (uint)i0 < (uint)f2 ? f0All[i0] : 0f;
            float fv1 = f0All[i1];
            float fv2 = i2 < f2 ? f0All[i2] : 0f;
            f0_40[t] = m.TrF0B + fv0 * m.TrF0W[0] + fv1 * m.TrF0W[1] + fv2 * m.TrF0W[2];
            float nv0 = (uint)i0 < (uint)f2 ? nAll[i0] : 0f;
            float nv1 = nAll[i1];
            float nv2 = i2 < f2 ? nAll[i2] : 0f;
            n_40[t] = m.TrNB + nv0 * m.TrNW[0] + nv1 * m.TrNW[1] + nv2 * m.TrNW[2];
        }

        double phase = 0.0;
        for (int k = 0; k < f2; k++)
        {
            phase += f0All[k] * (300.0 / 24000.0);
            ph80[k] = (float)(phase - Math.Floor(phase));
            dph80[k] = k + 1 < f2 ? (float)(f0All[k + 1] * (300.0 / 24000.0)) : 0f;
        }
        return total40;
    }

    static void RunConvNeXt(
        ref MesmModel.ConvNeXtBlock blk,
        float* x, int frames,
        float* tmp, float* norm, float* mid,
        byte* q, float* qScale, int* qZp,
        float* emaState)
    {
        int dim = blk.Dim;
        MesmKernels.DepthwiseConv1d(x, frames, 0, frames, dim, blk.Kernel, blk.Dilation, blk.DwW, blk.DwB, tmp);
        if (blk.HasEma && emaState != null)
            MesmKernels.BiEma(x, tmp, frames, dim, blk.EmaAf, blk.EmaAb, blk.EmaSc, emaState);
        MesmKernels.LayerNorm(tmp, frames, blk.Ln, 1e-5f, norm);
        MesmKernels.QuantizeU8(norm, dim, frames, dim, blk.Pw1.KPad, q, qScale, qZp);
        MesmKernels.QuantLinearGemm(q, qScale, qZp, frames, blk.Pw1, mid, blk.Hidden, MesmAct.Gelu, false);
        MesmKernels.QuantizeU8(mid, blk.Hidden, frames, blk.Hidden, blk.Pw2.KPad, q, qScale, qZp);
        MesmKernels.QuantLinearGemm(q, qScale, qZp, frames, blk.Pw2, x, dim, MesmAct.None, true);
    }

    void ResetStageWatermarks()
    {
        doneTr0 = 0;
        doneTr1 = 0;
        doneTr2 = 0;
        for (int b = 0; b <= m.HBlocks; b++) doneH[b] = 0;
    }

    void RunHeadChunk(int total40, int f80Start, int f80Count, float* outHead642)
    {
        int total80 = total40 * 2;
        int hInpHalf = m.HInpK >> 1;
        int hHalf = m.HBlkK >> 1;
        int* wantH = stackalloc int[m.HBlocks + 1];
        wantH[m.HBlocks] = Math.Min(total80, f80Start + f80Count);
        for (int b = m.HBlocks - 1; b >= 0; b--)
            wantH[b] = Math.Min(total80, wantH[b + 1] + hHalf);

        int wantTr2_80 = Math.Min(total80, wantH[0] + hInpHalf);
        int wantTr2_40 = Math.Min(total40, (wantTr2_80 + 1) >> 1);
        int wantTr1 = Math.Min(total40, wantTr2_40 + 2);
        int wantTr0 = Math.Min(total40, wantTr1 + 2);

        int aDim = m.AcousticL2.Rows;
        int aresDim = m.TrAres.Rows;
        if (wantTr0 > doneTr0)
        {
            int inLo = Math.Max(0, doneTr0 - 2);
            int inHi = Math.Min(total40, wantTr0 + 2);
            int inLen = inHi - inLo;
            int in0 = m.TrunkBlocks[0].InCh;
            for (int i = 0; i < inLen; i++)
            {
                int t = inLo + i;
                int tok = frameTok[t];
                float* dst = trIn + i * in0;
                Buffer.MemoryCopy(aTok + tok * aDim, dst, aDim * 4, aDim * 4);
                dst[aDim] = f0_40[t];
                dst[aDim + 1] = n_40[t];
            }
            RunTrunkBlockRange(ref m.TrunkBlocks[0], trIn, inLo, inHi, doneTr0, wantTr0, total40, trB0, false);
            doneTr0 = wantTr0;
        }

        if (wantTr1 > doneTr1)
        {
            int inLo = Math.Max(0, doneTr1 - 2);
            int inHi = Math.Min(total40, wantTr1 + 2);
            int inLen = inHi - inLo;
            int in1 = m.TrunkBlocks[1].InCh;
            int b0Out = m.TrunkBlocks[0].OutCh;
            for (int i = 0; i < inLen; i++)
            {
                int t = inLo + i;
                int tok = frameTok[t];
                float* dst = trIn + i * in1;
                Buffer.MemoryCopy(trB0 + t * b0Out, dst, b0Out * 4, b0Out * 4);
                Buffer.MemoryCopy(aresTok + tok * aresDim, dst + b0Out, aresDim * 4, aresDim * 4);
                dst[b0Out + aresDim] = f0_40[t];
                dst[b0Out + aresDim + 1] = n_40[t];
            }
            RunTrunkBlockRange(ref m.TrunkBlocks[1], trIn, inLo, inHi, doneTr1, wantTr1, total40, trB1, false);
            doneTr1 = wantTr1;
        }

        if (wantTr2_40 > doneTr2)
        {
            int inLo = Math.Max(0, doneTr2 - 1);
            int inHi = Math.Min(total40, wantTr2_40 + 2);
            int inLen = inHi - inLo;
            int in2 = m.TrunkBlocks[2].InCh;
            int b1Out = m.TrunkBlocks[1].OutCh;
            for (int i = 0; i < inLen; i++)
            {
                int t = inLo + i;
                int tok = frameTok[t];
                float* dst = trIn + i * in2;
                Buffer.MemoryCopy(trB1 + t * b1Out, dst, b1Out * 4, b1Out * 4);
                Buffer.MemoryCopy(aresTok + tok * aresDim, dst + b1Out, aresDim * 4, aresDim * 4);
                dst[b1Out + aresDim] = f0_40[t];
                dst[b1Out + aresDim + 1] = n_40[t];
            }
            RunTrunkBlockRange(ref m.TrunkBlocks[2], trIn, inLo, inHi, doneTr2, wantTr2_40, total40, trB2, true);
            doneTr2 = wantTr2_40;
        }

        int dim = m.HDim;
        int layerFloats = layerStride80 * dim;
        int tr2Out = m.TrunkBlocks[2].OutCh;
        if (wantH[0] > doneH[0])
        {
            int start0 = doneH[0];
            int count0 = wantH[0] - start0;
            float* dst0 = hLayersBuf + start0 * dim;
            MesmKernels.QuantizeIm2ColU8(trB2, doneTr2 * 2, start0, count0, tr2Out, m.HInpK, m.HeadInp.KPad, decQ, decQScale, decQZp);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, count0, m.HeadInp, dst0, dim, MesmAct.None, false);
            MesmKernels.LayerNorm(dst0, count0, m.HeadN0, m.Eps, dst0);
            doneH[0] = wantH[0];
        }

        for (int b = 0; b < m.HBlocks; b++)
        {
            if (wantH[b + 1] <= doneH[b + 1]) continue;
            int start = doneH[b + 1];
            int count = wantH[b + 1] - start;
            float* srcLayer = hLayersBuf + b * layerFloats;
            float* dstLayer = hLayersBuf + (b + 1) * layerFloats + start * dim;
            ref var blk = ref m.HeadBlockWeights[b];
            MesmKernels.DepthwiseConv1d(srcLayer, doneH[b], start, count, dim, blk.Kernel, blk.Dilation, blk.DwW, blk.DwB, hTmp);
            MesmKernels.LayerNorm(hTmp, count, blk.Ln, 1e-5f, hNorm);
            MesmKernels.QuantizeU8(hNorm, dim, count, dim, blk.Pw1.KPad, decQ, decQScale, decQZp);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, count, blk.Pw1, hMid, blk.Hidden, MesmAct.Gelu, false);
            MesmKernels.QuantizeU8(hMid, blk.Hidden, count, blk.Hidden, blk.Pw2.KPad, decQ, decQScale, decQZp);
            Buffer.MemoryCopy(srcLayer + start * dim, dstLayer, (long)count * dim * 4, (long)count * dim * 4);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, count, blk.Pw2, dstLayer, dim, MesmAct.None, true);
            doneH[b + 1] = wantH[b + 1];
        }

        float* lastLayer = hLayersBuf + m.HBlocks * layerFloats;
        MesmKernels.LayerNorm(lastLayer + f80Start * dim, f80Count, m.HeadN1, m.Eps, hNorm);
        MesmKernels.QuantizeU8(hNorm, dim, f80Count, dim, m.HeadOut.KPad, decQ, decQScale, decQZp);
        MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, f80Count, m.HeadOut, outHead642, 2 * MesmModel.OutChannels, MesmAct.None, false);
    }

    void RunTrunkBlockRange(ref MesmModel.TrunkBlock blk, float* x, int inLo, int inHi, int outStart, int outEnd, int total40, float* outFull, bool upsample)
    {
        int inFrames = inHi - inLo;
        int outCount = outEnd - outStart;
        int inCh = blk.InCh;
        int outCh = blk.OutCh;
        MesmKernels.AffineLeakyRelu02(x, trNorm, inFrames, inCh, blk.N1A, blk.N1B);

        if (!upsample)
        {
            int c1Lo = Math.Max(0, outStart - 1);
            int c1Hi = Math.Min(total40, outEnd + 1);
            int c1Len = c1Hi - c1Lo;
            MesmKernels.QuantizeIm2ColU8(trNorm, inFrames, c1Lo - inLo, c1Len, inCh, 3, blk.C1.KPad, decQ, decQScale, decQZp);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, c1Len, blk.C1, trC1, outCh, MesmAct.LeakyRelu02, false);
            float* outDst = outFull + outStart * outCh;
            MesmKernels.QuantizeIm2ColU8(trC1, c1Len, outStart - c1Lo, outCount, outCh, 3, blk.C2.KPad, decQ, decQScale, decQZp);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, outCount, blk.C2, outDst, outCh, MesmAct.None, false);
            MesmKernels.QuantizeU8(x + (outStart - inLo) * inCh, inCh, outCount, inCh, blk.Sc.KPad, decQ, decQScale, decQZp);
            MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, outCount, blk.Sc, outDst, outCh, MesmAct.None, true);
            MesmKernels.Scale(outDst, outCount * outCh, SqrtHalf);
            return;
        }

        int upStart80 = inLo * 2;
        int upLen80 = inFrames * 2;
        for (int t = 0; t < inFrames; t++)
        {
            float* x0 = trNorm + t * inCh;
            bool hasNext = t + 1 < inFrames && inLo + t + 1 < total40;
            float* x1 = hasNext ? trNorm + (t + 1) * inCh : null;
            float* y0 = trUp + (2 * t) * inCh;
            float* y1 = trUp + (2 * t + 1) * inCh;
            for (int c = 0; c < inCh; c++)
            {
                float* pw = blk.UpW + c * 3;
                float pb = blk.UpB[c];
                y0[c] = x0[c] * pw[1] + pb;
                y1[c] = x0[c] * pw[2] + (x1 != null ? x1[c] * pw[0] : 0f) + pb;
            }
        }

        int total80 = total40 * 2;
        int outStart80 = outStart * 2;
        int outCount80 = outCount * 2;
        int c1Lo80 = Math.Max(0, outStart80 - 1);
        int c1Hi80 = Math.Min(total80, outStart80 + outCount80 + 1);
        int c1Len80 = c1Hi80 - c1Lo80;
        MesmKernels.QuantizeIm2ColU8(trUp, upLen80, c1Lo80 - upStart80, c1Len80, inCh, 3, blk.C1.KPad, decQ, decQScale, decQZp);
        MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, c1Len80, blk.C1, trC1, outCh, MesmAct.LeakyRelu02, false);
        float* outDst80 = outFull + outStart80 * outCh;
        MesmKernels.QuantizeIm2ColU8(trC1, c1Len80, outStart80 - c1Lo80, outCount80, outCh, 3, blk.C2.KPad, decQ, decQScale, decQZp);
        MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, outCount80, blk.C2, outDst80, outCh, MesmAct.None, false);
        MesmKernels.QuantizeU8(x + (outStart - inLo) * inCh, inCh, outCount, inCh, blk.Sc.KPad, decQ, decQScale, decQZp);
        MesmKernels.QuantLinearGemm(decQ, decQScale, decQZp, outCount, blk.Sc, trC1, outCh, MesmAct.None, false);
        for (int t = 0; t < outCount; t++)
        {
            float* sc = trC1 + t * outCh;
            float* y0 = outDst80 + (2 * t) * outCh;
            float* y1 = outDst80 + (2 * t + 1) * outCh;
            MesmKernels.AddScaledPair(y0, y1, sc, outCh, SqrtHalf);
        }
    }

    int RunVocoderChunk(int f80Start, int f80Count, int total80, ReadOnlySpan<float> znExt, bool useZnExt, float* outPcm)
    {
        int subCount = f80Count * 2;
        bool isFirstChunk = f80Start == 0;
        bool isLastChunk = f80Start + f80Count == total80;
        int outSamples = (subCount - (isFirstChunk ? 1 : 0) + (isLastChunk ? 1 : 0)) * MesmModel.HopSize;
        Mem.Clear((byte*)outPcm, (nuint)(outSamples * 4));
        if (!isFirstChunk)
            Buffer.MemoryCopy(olaTail, outPcm, MesmModel.HopSize * 4, MesmModel.HopSize * 4);

        for (int i = 0; i < f80Count; i++)
        {
            int mIdx = f80Start + i;
            float* dst = excBuf + MesmModel.HopSize + i * 300;
            float fCur = f0All[mIdx];
            int hCur = fCur > 10f ? HarmonicCount(fCur) : 0;
            if (hCur <= 0)
            {
                Mem.Clear((byte*)dst, 300 * 4);
                continue;
            }
            if (mIdx == 0)
                MesmKernels.HarmonicExcite150(dst, ph80[0], 0f, hCur, 0f);
            else
                MesmKernels.HarmonicExcite150(dst, ph80[mIdx - 1], dph80[mIdx - 1], hCur, 150.5f / 300f);
            MesmKernels.HarmonicExcite150(dst + 150, ph80[mIdx], dph80[mIdx], hCur, 0.5f / 300f);
        }

        if (isFirstChunk)
        {
            for (int i = 0; i < MesmModel.HopSize; i++) excBuf[i] = excBuf[300 - i];
        }
        else
        {
            float fPrev = f0All[f80Start - 1];
            int hPrev = fPrev > 10f ? HarmonicCount(fPrev) : 0;
            MesmKernels.HarmonicExcite150(excBuf, ph80[f80Start - 1], dph80[f80Start - 1], hPrev, 0.5f / 300f);
        }

        var tbl = m.Vocoder;
        int s = 0;
        const int lanes = 16;
        float* delaySteps = stackalloc float[lanes];
        while (s + lanes <= subCount)
        {
            for (int l = 0; l < lanes; l++)
            {
                int subGlobal = f80Start * 2 + s + l;
                int excOff = (s + l) * MesmModel.HopSize;
                for (int i = 0; i < MesmModel.FftSize; i++)
                    fftInSoa[i * lanes + l] = excBuf[excOff + i] * tbl.AnaWin[i];
                if (useZnExt)
                {
                    int zBase = subGlobal * MesmModel.HopSize - MesmModel.HopSize;
                    for (int i = 0; i < MesmModel.FftSize; i++)
                    {
                        int zi = zBase + i;
                        float zv = (uint)zi < (uint)znExt.Length ? znExt[zi] : 0f;
                        frameIn1[i] = zv * tbl.AnaWin[i];
                    }
                    MesmKernels.Forward300(tbl, frameIn1, frameRe1, frameIm1, frameWorkRe1, frameWorkIm1);
                    for (int k = 0; k < MesmModel.Bins; k++)
                    {
                        znReSoa[k * lanes + l] = frameRe1[k];
                        znImSoa[k * lanes + l] = frameIm1[k];
                    }
                }
            }
            MesmKernels.Forward300Batch(tbl, fftInSoa, lanes, fftReSoa, fftImSoa, fftWorkRe, fftWorkIm, fftScrRe, fftScrIm);
            if (!useZnExt)
            {
                uint s0 = rng0, s1 = rng1, s2 = rng2, s3 = rng3;
                for (int l = 0; l < lanes; l++)
                {
                    int subLocal = s + l;
                    int subGlobal = f80Start * 2 + subLocal;
                    int mIdx = subGlobal >> 1;
                    if (mIdx >= total80) mIdx = total80 - 1;
                    delaySteps[l] = DelayScale / MathF.Max(f0All[mIdx], 60f) * MathF.Tanh(hOut[subLocal * MesmModel.OutChannels + 320]);
                    uint r = s0 + s3; uint t = s1 << 9; s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = (s3 << 11) | (s3 >> 21);
                    noiseDc16[l] = ((int)(r & 0xFFu) + (int)((r >> 8) & 0xFFu) - 255) * NoiseDcScale;
                    for (int k = 1; k < 150; k++)
                    {
                        int nOff = (k - 1) * lanes + l;
                        r = s0 + s3; t = s1 << 9; s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = (s3 << 11) | (s3 >> 21);
                        noiseAcRe16[nOff] = ((int)(r & 0xFFu) + (int)((r >> 8) & 0xFFu) - 255) * NoiseAcScale;
                        noiseAcIm16[nOff] = ((int)((r >> 16) & 0xFFu) + (int)((r >> 24) & 0xFFu) - 255) * NoiseAcScale;
                    }
                    r = s0 + s3; t = s1 << 9; s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = (s3 << 11) | (s3 >> 21);
                    noiseDc16[16 + l] = ((int)(r & 0xFFu) + (int)((r >> 8) & 0xFFu) - 255) * NoiseDcScale;
                }
                rng0 = s0; rng1 = s1; rng2 = s2; rng3 = s3;
            }
            else
            {
                for (int l = 0; l < lanes; l++)
                {
                    int subLocal = s + l;
                    int subGlobal = f80Start * 2 + subLocal;
                    int mIdx = subGlobal >> 1;
                    if (mIdx >= total80) mIdx = total80 - 1;
                    delaySteps[l] = DelayScale / MathF.Max(f0All[mIdx], 60f) * MathF.Tanh(hOut[subLocal * MesmModel.OutChannels + 320]);
                }
            }
            MesmKernels.FilterSpectrumBatch16(tbl, hOut + s * MesmModel.OutChannels, delaySteps, fftReSoa, fftImSoa, znReSoa, znImSoa, useZnExt, noiseDc16, noiseAcRe16, noiseAcIm16);
            MesmKernels.Inverse300Batch(tbl, fftReSoa, fftImSoa, lanes, fftOutSoa, fftWorkRe, fftWorkIm, fftScrRe, fftScrIm);
            for (int l = 0; l < lanes; l++)
            {
                int subLocal = s + l;
                int outBase = (subLocal - (isFirstChunk ? 1 : 0)) * MesmModel.HopSize;
                int iStart = isFirstChunk && subLocal == 0 ? MesmModel.HopSize : 0;
                for (int i = iStart; i < MesmModel.FftSize; i++)
                {
                    float sample = fftOutSoa[i * lanes + l] * tbl.SynWin[i];
                    int outIdx = outBase + i;
                    if (outIdx < outSamples) outPcm[outIdx] += sample;
                    else olaTail[outIdx - outSamples] = sample;
                }
            }
            s += lanes;
        }
        for (; s < subCount; s++)
        {
            int subGlobal = f80Start * 2 + s;
            int excOff = s * MesmModel.HopSize;
            for (int i = 0; i < MesmModel.FftSize; i++)
                frameIn1[i] = excBuf[excOff + i] * tbl.AnaWin[i];
            MesmKernels.Forward300(tbl, frameIn1, frameRe1, frameIm1, frameWorkRe1, frameWorkIm1);
            if (useZnExt)
            {
                int zBase = subGlobal * MesmModel.HopSize - MesmModel.HopSize;
                for (int i = 0; i < MesmModel.FftSize; i++)
                {
                    int zi = zBase + i;
                    float zv = (uint)zi < (uint)znExt.Length ? znExt[zi] : 0f;
                    frameIn1[i] = zv * tbl.AnaWin[i];
                }
                MesmKernels.Forward300(tbl, frameIn1, znReSoa, znImSoa, frameWorkRe1, frameWorkIm1);
            }
            int mIdx = subGlobal >> 1;
            if (mIdx >= total80) mIdx = total80 - 1;
            float* ch = hOut + s * MesmModel.OutChannels;
            float delayStep = DelayScale / MathF.Max(f0All[mIdx], 60f) * MathF.Tanh(ch[320]);
            FilterSpectrumSingle(tbl, ch, delayStep, useZnExt);
            MesmKernels.Inverse300(tbl, frameRe1, frameIm1, frameOut1, frameWorkRe1, frameWorkIm1);
            int outBase = (s - (isFirstChunk ? 1 : 0)) * MesmModel.HopSize;
            int iStart = isFirstChunk && s == 0 ? MesmModel.HopSize : 0;
            for (int i = iStart; i < MesmModel.FftSize; i++)
            {
                float sample = frameOut1[i] * tbl.SynWin[i];
                int outIdx = outBase + i;
                if (outIdx < outSamples) outPcm[outIdx] += sample;
                else olaTail[outIdx - outSamples] = sample;
            }
        }
        return outSamples;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    void FilterSpectrumSingle(in MesmModel.Fft300Tables tbl, float* ch, float delayStep, bool useZnExt)
    {
        float cosD = 1f, sinD = 0f;
        VectorMath.SinCos(delayStep, out float stepS, out float stepC);
        for (int k = 0; k < MesmModel.Bins; k++)
        {
            if (k == 64 || k == 128) VectorMath.SinCos(delayStep * k, out sinD, out cosD);
            int idx = tbl.MelIdx[k];
            float frac = tbl.MelFrac[k];
            float oneMinus = 1f - frac;
            float logH = ch[idx] * oneMinus + ch[idx + 1] * frac;
            float hr = ch[80 + idx] * oneMinus + ch[80 + idx + 1] * frac;
            float hi = ch[160 + idx] * oneMinus + ch[160 + idx + 1] * frac;
            float logN = ch[240 + idx] * oneMinus + ch[240 + idx + 1] * frac;
            float magH = VectorMath.Exp(logH > 6f ? 6f : logH);
            float norm = MathF.Sqrt(hr * hr + hi * hi);
            float scaleH = magH / (norm > 1e-4f ? norm : 1e-4f);
            float magN = VectorMath.Exp(logN > 6f ? 6f : logN);

            float fr = (hr * cosD - hi * sinD) * scaleH;
            float fi = (hr * sinD + hi * cosD) * scaleH;
            float xr = frameRe1[k];
            float xi = frameIm1[k];
            float yr = xr * fr - xi * fi;
            float yi = xr * fi + xi * fr;

            if (useZnExt)
            {
                yr += magN * znReSoa[k];
                yi += magN * znImSoa[k];
            }
            else if (k == 0 || k == 150)
            {
                yr += magN * NextTriangularNoise() * NoiseDcScale;
                yi = 0f;
            }
            else
            {
                yr += magN * NextTriangularNoise() * NoiseAcScale;
                yi += magN * NextTriangularNoise() * NoiseAcScale;
            }
            frameRe1[k] = yr;
            frameIm1[k] = yi;

            float nc = cosD * stepC - sinD * stepS;
            sinD = sinD * stepC + cosD * stepS;
            cosD = nc;
        }
    }

    int HarmonicCount(float f0)
    {
        int h = (int)(10999.9990234375f / f0);
        if (h > m.MaxHarmonics) h = m.MaxHarmonics;
        while (h > 0 && f0 * h >= 11000f) h--;
        return h;
    }

    void Enter()
    {
        int previous = Interlocked.CompareExchange(ref lifecycle, 1, 0);
        if (previous == 2) throw new ObjectDisposedException(nameof(MesmStream));
        if (previous != 0) throw new InvalidOperationException("Mesm stream is already active.");
    }

    void Exit() => Volatile.Write(ref lifecycle, 0);

    public int Stream(ReadOnlySpan<int> ids, AudioSink sink, float speed = 1f, uint seed = 1, CancellationToken cancellation = default)
    {
        Enter();
        try { return StreamCore(ids, sink, speed, seed, cancellation); }
        finally { Exit(); }
    }

    int StreamCore(ReadOnlySpan<int> ids, AudioSink sink, float speed, uint seed, CancellationToken cancellation)
    {
        if (sink == null) throw new ArgumentNullException(nameof(sink));
        cancellation.ThrowIfCancellationRequested();
        SeedRng(seed);
        int total40 = RunTextStage(ids, speed);
        int total80 = total40 * 2;
        ResetStageWatermarks();
        Mem.Clear((byte*)olaTail, MesmModel.HopSize * 4);
        int written = 0;
        for (int f = 0; f < total80; f += MesmModel.StepFrames)
        {
            cancellation.ThrowIfCancellationRequested();
            int count = Math.Min(MesmModel.StepFrames, total80 - f);
            RunHeadChunk(total40, f, count, hOut);
            int samples = RunVocoderChunk(f, count, total80, ReadOnlySpan<float>.Empty, false, stepWave);
            sink(new ReadOnlySpan<float>(stepWave, samples));
            written += samples;
        }
        return written;
    }

    public float[] Synthesize(ReadOnlySpan<int> ids, float speed = 1f, uint seed = 1)
    {
        Enter();
        try { return SynthesizeCore(ids, speed, seed); }
        finally { Exit(); }
    }

    float[] SynthesizeCore(ReadOnlySpan<int> ids, float speed, uint seed)
    {
        SeedRng(seed);
        int total40 = RunTextStage(ids, speed);
        int total80 = total40 * 2;
        ResetStageWatermarks();
        var audio = new float[total40 * 600];
        Mem.Clear((byte*)olaTail, MesmModel.HopSize * 4);
        int written = 0;
        for (int f = 0; f < total80; f += MesmModel.StepFrames)
        {
            int count = Math.Min(MesmModel.StepFrames, total80 - f);
            RunHeadChunk(total40, f, count, hOut);
            int samples = RunVocoderChunk(f, count, total80, ReadOnlySpan<float>.Empty, false, stepWave);
            new ReadOnlySpan<float>(stepWave, samples).CopyTo(audio.AsSpan(written));
            written += samples;
        }
        return audio;
    }

    internal void DebugRun(ReadOnlySpan<int> ids, ReadOnlySpan<float> znExt, float speed, uint seed, out float[] f0, out float[] n, out float[] headOut, out float[] wave)
    {
        Enter();
        try { DebugRunCore(ids, znExt, speed, seed, out f0, out n, out headOut, out wave); }
        finally { Exit(); }
    }

    void DebugRunCore(ReadOnlySpan<int> ids, ReadOnlySpan<float> znExt, float speed, uint seed, out float[] f0, out float[] n, out float[] headOut, out float[] wave)
    {
        SeedRng(seed);
        int total40 = RunTextStage(ids, speed);
        int total80 = total40 * 2;
        ResetStageWatermarks();
        f0 = new float[total80];
        n = new float[total80];
        new ReadOnlySpan<float>(f0All, total80).CopyTo(f0);
        new ReadOnlySpan<float>(nAll, total80).CopyTo(n);
        headOut = new float[total80 * 2 * MesmModel.OutChannels];
        wave = new float[total40 * 600];
        Mem.Clear((byte*)olaTail, MesmModel.HopSize * 4);
        bool useZn = !znExt.IsEmpty;
        int written = 0;
        for (int f = 0; f < total80; f += MesmModel.StepFrames)
        {
            int count = Math.Min(MesmModel.StepFrames, total80 - f);
            RunHeadChunk(total40, f, count, hOut);
            new ReadOnlySpan<float>(hOut, count * 2 * MesmModel.OutChannels).CopyTo(headOut.AsSpan(f * 2 * MesmModel.OutChannels));
            int samples = RunVocoderChunk(f, count, total80, znExt, useZn, stepWave);
            new ReadOnlySpan<float>(stepWave, samples).CopyTo(wave.AsSpan(written));
            written += samples;
        }
    }

    public void Dispose()
    {
        int previous = Interlocked.CompareExchange(ref lifecycle, 2, 0);
        if (previous == 2) return;
        if (previous != 0) throw new InvalidOperationException("Cannot dispose an active Mesm stream.");
        if (tokArena.Base != null) { tokArena.Free(); tokArena = default; }
        if (frameArena.Base != null) { frameArena.Free(); frameArena = default; }
        if (decArena.Base != null) { decArena.Free(); decArena = default; }
    }
}

public sealed class MesmSpeechBackend : ISpeechBackend
{
    readonly MesmModel model;
    readonly MesmStream stream;
    readonly Func<string, string> phonemize;
    readonly bool ownsModel;
    int lifecycle;

    public string EngineId => "mesm-v5";
    public string Locale { get; }
    public string VoiceId { get; }
    public int SampleRate => MesmModel.SampleRate;
    public float Speed { get; set; } = 1f;
    public uint Seed { get; set; } = 1;

    public MesmSpeechBackend(MesmModel model, Func<string, string> phonemize, string voiceId = "heart", string locale = "en-US", bool ownsModel = false)
    {
        this.model = model ?? throw new ArgumentNullException(nameof(model));
        this.phonemize = phonemize ?? throw new ArgumentNullException(nameof(phonemize));
        VoiceId = string.IsNullOrWhiteSpace(voiceId) ? throw new ArgumentException("Expected voice id.", nameof(voiceId)) : voiceId;
        Locale = string.IsNullOrWhiteSpace(locale) ? throw new ArgumentException("Expected locale.", nameof(locale)) : locale;
        this.ownsModel = ownsModel;
        stream = new MesmStream(model);
    }

    public int Synthesize(string text, AudioSink sink, CancellationToken cancellation)
    {
        int previous = Interlocked.CompareExchange(ref lifecycle, 1, 0);
        if (previous == 2) throw new ObjectDisposedException(nameof(MesmSpeechBackend));
        if (previous != 0) throw new InvalidOperationException("Mesm speech backend is already active.");
        try
        {
            if (sink == null) throw new ArgumentNullException(nameof(sink));
            cancellation.ThrowIfCancellationRequested();
            string phonemes = phonemize(text);
            int[] ids = MesmTokenizer.Encode(phonemes);
            return stream.Stream(ids, sink, Speed, Seed, cancellation);
        }
        finally { Volatile.Write(ref lifecycle, 0); }
    }

    public void Dispose()
    {
        int previous = Interlocked.CompareExchange(ref lifecycle, 2, 0);
        if (previous == 2) return;
        if (previous != 0) throw new InvalidOperationException("Cannot dispose an active Mesm speech backend.");
        stream.Dispose();
        if (ownsModel) model.Dispose();
    }
}

internal static class MesmPinnedInstallation
{
    internal const string EngineId = "mesm-v5";
    internal const string Locale = "en-US";
    internal const string VoiceId = "v59_hq";
    internal const string ModelRelativePath = "models/v59_hq.pdn5";
    internal const string LexiconRelativePath = "frontend/us_neon.plx3";
    internal const int ModelLength = 1056430;
    internal const int LexiconLength = 440605;
    internal const string ModelSha256 = "f8656f9cb331e641b0867854de3d38ec9430eacf8bfb1eac69e36dfc7bc28c89";
    internal const string LexiconSha256 = "282215a2c8dff0bdabe12c454a40026a3fb2d620d7a3e1725cf02366fda174d3";

    internal static string ValidateUnityHqDirectory(string directory, string unityDataPath) =>
        SanoExternalInstallation.ValidateExternalDirectory(directory, unityDataPath, "Mesm HQ",
            new[] { ModelRelativePath, LexiconRelativePath });

    internal static MesmSpeechBackend OpenUnityHq(string directory, string unityDataPath) =>
        OpenHq(ValidateUnityHqDirectory(directory, unityDataPath));

    internal static MesmSpeechBackend OpenHq(string directory)
    {
        if (!SanoExternalInstallation.IsOrdinaryAbsolutePath(directory, Path.DirectorySeparatorChar == '\\'))
            throw new ArgumentException("Mesm HQ requires an ordinary absolute local installation directory.", nameof(directory));
        string root = Path.GetFullPath(directory);
        if (string.Equals(root, Path.GetPathRoot(root), StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Mesm HQ installation cannot be a filesystem root.", nameof(directory));
        byte[] modelBytes = ReadPinned(Path.Combine(root, ModelRelativePath), ModelLength, ModelSha256);
        byte[] lexiconBytes = ReadPinned(Path.Combine(root, LexiconRelativePath), LexiconLength, LexiconSha256);
        var lexicon = Plx3Lexicon.Load(lexiconBytes);
        var model = MesmModel.Load(modelBytes);
        try { return new MesmSpeechBackend(model, lexicon.Phonemize, VoiceId, Locale, ownsModel: true); }
        catch { model.Dispose(); throw; }
    }

    internal static byte[] ReadPinned(string path, int expectedLength, string expectedSha256)
    {
        if (!File.Exists(path)) throw new FileNotFoundException("Missing pinned Mesm asset: " + path, path);
        using var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (input.Length != expectedLength) throw new InvalidDataException("Pinned Mesm asset length mismatch: " + path);
        var bytes = new byte[expectedLength];
        int read = 0;
        while (read < bytes.Length)
        {
            int count = input.Read(bytes, read, bytes.Length - read);
            if (count == 0) throw new InvalidDataException("Pinned Mesm asset ended early: " + path);
            read += count;
        }
        if (input.ReadByte() != -1) throw new InvalidDataException("Pinned Mesm asset grew while reading: " + path);
        using var sha = SHA256.Create();
        string actual = BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
        if (!string.Equals(actual, expectedSha256, StringComparison.Ordinal))
            throw new InvalidDataException("Pinned Mesm asset SHA256 mismatch: " + path);
        return bytes;
    }
}

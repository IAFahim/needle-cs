using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace Needle;

public sealed unsafe class MesmModel : IDisposable
{
    public const int SampleRate = 24000;
    public const int FftSize = 300;
    public const int HalfFft = 150;
    public const int HopSize = 150;
    public const int Bins = 151;
    public const int StepFrames = 48;
    public const int OutChannels = 321;

    internal struct QuantLinear
    {
        public int Rows;
        public int Cols;
        public int KPad;
        public sbyte* Weights;
        public float* Scales;
        public int* RowSums;
        public float* Bias;
    }

    internal struct FloatLinear
    {
        public int Rows;
        public int Cols;
        public float* Weights;
        public float* Bias;
    }

    internal struct LayerNormParams
    {
        public int Dim;
        public float* Gamma;
        public float* Beta;
    }

    internal struct ConvNeXtBlock
    {
        public int Dim;
        public int Hidden;
        public int Kernel;
        public int Dilation;
        public float* DwW;
        public float* DwB;
        public bool HasEma;
        public float* EmaAf;
        public float* EmaAb;
        public float* EmaSc;
        public LayerNormParams Ln;
        public QuantLinear Pw1;
        public QuantLinear Pw2;
    }

    internal struct RaBlock
    {
        public LayerNormParams Ln1;
        public QuantLinear Qkv;
        public QuantLinear Out;
        public LayerNormParams Ln2;
        public QuantLinear Pw1;
        public QuantLinear Pw2;
    }

    internal struct TrunkBlock
    {
        public int InCh;
        public int OutCh;
        public float* N1A;
        public float* N1B;
        public bool HasUpsample;
        public float* UpW;
        public float* UpB;
        public QuantLinear C1;
        public QuantLinear C2;
        public QuantLinear Sc;
    }

    internal struct Fft300Tables
    {
        public float* Tw150Re;
        public float* Tw150Im;
        public float* Tw30Re;
        public float* Tw30Im;
        public float* SplitRe;
        public float* SplitIm;
        public float* AnaWin;
        public float* SynWin;
        public int* MelIdx;
        public float* MelFrac;
    }

    struct RawTensor
    {
        public string Name;
        public int Dtype;
        public int Rows;
        public int Cols;
        public int Group;
        public float[] Data;
    }

    Arena arena;
    bool disposed;

    public int EncDim { get; private set; }
    public int EncHidden { get; private set; }
    public int EncBlocks { get; private set; }
    public int EncKernel { get; private set; }
    public bool HasEma { get; private set; }
    public bool HasRa { get; private set; }
    public int RaLayers { get; private set; }
    public int RaWin { get; private set; }
    public int RaHeads { get; private set; }
    public int UHidden { get; private set; }
    public int UKernel { get; private set; }
    public int MaxDur { get; private set; }
    public int FDim { get; private set; }
    public int FHidden { get; private set; }
    public int FBlocks { get; private set; }
    public int FKernel { get; private set; }
    public int FFnHidden { get; private set; }
    public int FFn1Dilation { get; private set; }
    public int HDim { get; private set; }
    public int HHidden { get; private set; }
    public int HBlocks { get; private set; }
    public int HFactor { get; private set; }
    public int NMel { get; private set; }
    public int TrOutDim { get; private set; }
    public int HInpK { get; private set; }
    public int HBlkK { get; private set; }
    public int Vocab { get; private set; }
    public int MaxHarmonics { get; private set; }
    public float Eps { get; private set; }
    public long WeightBytes { get; private set; }

    internal float* Emb;
    internal LayerNormParams EncLn0;
    internal ConvNeXtBlock[] EncBlockWeights = Array.Empty<ConvNeXtBlock>();
    internal RaBlock EncRa;
    internal LayerNormParams EncNorm;
    internal ConvNeXtBlock DurationBlock;
    internal FloatLinear DurationProj;
    internal QuantLinear AcousticL1;
    internal QuantLinear AcousticL2;
    internal float* FInTokW;
    internal float* FInMeanW;
    internal float* FInPosW;
    internal float* FInB;
    internal ConvNeXtBlock[] FBlockWeights = Array.Empty<ConvNeXtBlock>();
    internal ConvNeXtBlock FFn0;
    internal ConvNeXtBlock FFn1;
    internal LayerNormParams FFnNorm;
    internal FloatLinear FFnProj;
    internal float* TrF0W;
    internal float TrF0B;
    internal float* TrNW;
    internal float TrNB;
    internal QuantLinear TrAres;
    internal TrunkBlock[] TrunkBlocks = Array.Empty<TrunkBlock>();
    internal QuantLinear HeadInp;
    internal LayerNormParams HeadN0;
    internal ConvNeXtBlock[] HeadBlockWeights = Array.Empty<ConvNeXtBlock>();
    internal LayerNormParams HeadN1;
    internal QuantLinear HeadOut;
    internal Fft300Tables Vocoder;
    internal float* RopeInvFreq;

    MesmModel()
    {
    }

    public static MesmModel Load(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("Expected model path.", nameof(path));
        return Load(File.ReadAllBytes(path));
    }

    public static MesmModel Load(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 16 || bytes[0] != (byte)'P' || bytes[1] != (byte)'D' || bytes[2] != (byte)'N' || bytes[3] != (byte)'5')
            throw new InvalidDataException("Input is not a PDN5 model file.");
        int flags = ReadU16(bytes, 6);
        int nIc = ReadU16(bytes, 8);
        int nFc = ReadU16(bytes, 10);
        int nT = ReadU16(bytes, 12);
        int off = 16;
        if (off + nIc * 2 + nFc * 4 > bytes.Length) throw new InvalidDataException("Truncated PDN5 header.");
        var icfg = new short[nIc];
        for (int i = 0; i < nIc; i++, off += 2) icfg[i] = (short)ReadU16(bytes, off);
        var fcfg = new float[nFc];
        for (int i = 0; i < nFc; i++, off += 4) fcfg[i] = ReadF32(bytes, off);

        var names = new string[nT];
        var dtypes = new int[nT];
        var transFlags = new int[nT];
        var rows = new int[nT];
        var cols = new int[nT];
        var groups = new int[nT];
        var codeBytes = new int[nT];
        var scaleCounts = new int[nT];
        int totalCodes = 0;
        int totalScales = 0;
        int totalF16 = 0;
        var map = new Dictionary<string, RawTensor>(nT, StringComparer.Ordinal);

        for (int i = 0; i < nT; i++)
        {
            if (off >= bytes.Length) throw new InvalidDataException("Truncated PDN5 tensor table.");
            int nlen = bytes[off++];
            if (off + nlen + 7 > bytes.Length) throw new InvalidDataException("Truncated PDN5 tensor descriptor.");
            names[i] = Encoding.UTF8.GetString(bytes.Slice(off, nlen));
            off += nlen;
            int dtf = bytes[off++];
            int dtId = dtf & 0x0F;
            transFlags[i] = (dtf >> 4) & 0x0F;
            int r = ReadU16(bytes, off); off += 2;
            int c = ReadU16(bytes, off); off += 2;
            int grp = ReadU16(bytes, off); off += 2;
            int numel = checked(r * c);
            dtypes[i] = dtId;
            rows[i] = r;
            cols[i] = c;
            groups[i] = grp;
            if (dtId is 2 or 3 or 6)
            {
                int ng = grp > 0 ? (c + grp - 1) / grp : 1;
                int cb = dtId == 2 ? numel : dtId == 3 ? (numel + 1) >> 1 : (numel + 3) >> 2;
                int nsc = checked(r * ng);
                codeBytes[i] = cb;
                scaleCounts[i] = nsc;
                totalCodes = checked(totalCodes + cb);
                totalScales = checked(totalScales + nsc);
            }
            else if (dtId == 1)
            {
                totalF16 = checked(totalF16 + numel);
            }
            else if (dtId == 0)
            {
                throw new InvalidDataException($"Unsupported PDN5 dtype {dtId} for tensor {names[i]}.");
            }
            else
            {
                throw new InvalidDataException($"Unsupported PDN5 dtype {dtId} for tensor {names[i]}.");
            }
            if (!map.TryAdd(names[i], default))
                throw new InvalidDataException($"Duplicate PDN5 tensor {names[i]}.");
        }

        int codesBase = off;
        int scalesOff = checked(codesBase + totalCodes);
        int f16Off = checked(scalesOff + totalScales * 2);
        if (checked(f16Off + totalF16 * 2) > bytes.Length) throw new InvalidDataException("Truncated PDN5 tensor payload.");

        bool split = (flags & 1) != 0;
        var scalesRaw = split ? UnsplitU16(bytes, scalesOff, totalScales) : ReadU16Array(bytes, scalesOff, totalScales);
        var f16Raw = split ? UnsplitU16(bytes, f16Off, totalF16) : ReadU16Array(bytes, f16Off, totalF16);

        int cp = 0;
        int sp = 0;
        int fp = 0;
        for (int i = 0; i < nT; i++)
        {
            int r = rows[i];
            int c = cols[i];
            int numel = r * c;
            int dtId = dtypes[i];
            var data = new float[numel];
            if (dtId == 1)
            {
                for (int j = 0; j < numel; j++) data[j] = F16ToF32(f16Raw[fp++]);
            }
            else
            {
                int grp = groups[i] > 0 ? groups[i] : c;
                int ng = groups[i] > 0 ? (c + grp - 1) / grp : 1;
                var codeSlice = bytes.Slice(codesBase + cp, codeBytes[i]);
                cp += codeBytes[i];
                bool colMajor = dtId == 2 && (transFlags[i] & 1) != 0;
                for (int row = 0; row < r; row++)
                {
                    int rowBase = row * c;
                    int scBase = sp + row * ng;
                    for (int col = 0; col < c; col++)
                    {
                        int idx = rowBase + col;
                        int q;
                        if (dtId == 2) q = (sbyte)codeSlice[colMajor ? col * r + row : idx];
                        else if (dtId == 3)
                        {
                            int b = codeSlice[idx >> 1];
                            int nib = (idx & 1) == 0 ? (b & 0x0F) : (b >> 4);
                            q = (nib << 28) >> 28;
                        }
                        else
                        {
                            int b = codeSlice[idx >> 2];
                            int shift = (idx & 3) * 2;
                            q = (((b >> shift) & 3) << 30) >> 30;
                        }
                        float sc = F16ToF32(scalesRaw[scBase + col / grp]);
                        data[idx] = q * sc;
                    }
                }
                sp += scaleCounts[i];
            }
            map[names[i]] = new RawTensor
            {
                Name = names[i],
                Dtype = dtId,
                Rows = r,
                Cols = c,
                Group = groups[i],
                Data = data,
            };
        }

        var model = new MesmModel();
        model.Build(icfg, fcfg, map);
        return model;
    }

    void Build(short[] icfg, float[] fcfg, Dictionary<string, RawTensor> t)
    {
        if (icfg.Length < 25) throw new InvalidDataException("PDN5 config is too short.");
        EncDim = icfg[0];
        EncHidden = icfg[1];
        EncBlocks = icfg[2];
        EncKernel = icfg[3];
        HasEma = icfg[4] != 0;
        int raFlag = icfg[5];
        HasRa = (raFlag & 1) != 0;
        if (raFlag > 1)
        {
            RaLayers = (raFlag >> 1) & 15;
            RaWin = (raFlag >> 5) & 1023;
        }
        else
        {
            RaLayers = HasRa ? 1 : 0;
            RaWin = 0;
        }
        RaHeads = icfg[6];
        UHidden = icfg[7];
        UKernel = icfg[8];
        MaxDur = icfg[9];
        FDim = icfg[10];
        FHidden = icfg[11];
        FBlocks = icfg[12];
        FKernel = icfg[13];
        FFnHidden = icfg[14];
        HDim = icfg[15];
        HHidden = icfg[16];
        HBlocks = icfg[17];
        HFactor = icfg[18];
        NMel = icfg[19];
        TrOutDim = icfg[20];
        HInpK = icfg[22];
        HBlkK = icfg[23];
        Vocab = icfg[24];
        FFn1Dilation = icfg.Length > 38 && icfg[38] > 0 ? icfg[38] : 2;
        MaxHarmonics = fcfg.Length > 0 ? Math.Max(1, (int)fcfg[0]) : 200;
        Eps = fcfg.Length > 1 && fcfg[1] > 0 ? fcfg[1] : 1e-5f;

        if (NMel != 80 || HFactor != 2)
            throw new InvalidDataException($"Unsupported Mesm v5 model geometry: nMel={NMel}, hFactor={HFactor}.");
        if (HasRa && (EncDim <= 0 || RaHeads <= 0 || EncDim % RaHeads != 0))
            throw new InvalidDataException($"Unsupported Mesm v5 rotary attention geometry: encDim={EncDim}, raHeads={RaHeads}.");

        long totalBytes = 1 << 18;
        foreach (var kv in t)
        {
            var r = kv.Value;
            int kPad = (r.Cols + 63) & ~63;
            totalBytes += (long)r.Rows * kPad + (long)r.Data.Length * 4L + (long)r.Rows * 16L + 256;
        }
        int headDim = HasRa && RaHeads > 0 ? EncDim / RaHeads : 0;
        totalBytes += (long)(headDim / 2 + 16) * 4 + 4096;

        arena = new Arena((nuint)totalBytes);
        long used = 0;

        float* CopyFloats(ReadOnlySpan<float> src)
        {
            var dst = arena.TakeUncleared<float>((nuint)src.Length);
            src.CopyTo(new Span<float>(dst, src.Length));
            used += src.Length * 4L;
            return dst;
        }

        float* GetFloats(string name, int expectedRows = -1, int expectedCols = -1)
        {
            if (!t.TryGetValue(name, out var raw)) throw new InvalidDataException($"PDN5 model is missing tensor {name}.");
            if (expectedRows >= 0 && raw.Rows != expectedRows) throw new InvalidDataException($"Tensor {name} rows {raw.Rows} != {expectedRows}.");
            if (expectedCols >= 0 && raw.Cols != expectedCols) throw new InvalidDataException($"Tensor {name} cols {raw.Cols} != {expectedCols}.");
            return CopyFloats(raw.Data);
        }

        LayerNormParams GetLn(string prefix, int dim) => new()
        {
            Dim = dim,
            Gamma = GetFloats(prefix + ".g", 1, dim),
            Beta = GetFloats(prefix + ".b", 1, dim),
        };

        FloatLinear GetFloatLinear(string prefix, int rows, int cols) => new()
        {
            Rows = rows,
            Cols = cols,
            Weights = GetFloats(prefix + ".w", rows, cols),
            Bias = GetFloats(prefix + ".b", 1, rows),
        };

        QuantLinear GetQuantLinear(string prefix, bool hasBias, int expectedRows = -1, int expectedCols = -1, int convInCh = 0, int convKernel = 0)
        {
            string wName = prefix + ".w";
            if (!t.TryGetValue(wName, out var raw)) throw new InvalidDataException($"PDN5 model is missing tensor {wName}.");
            if (expectedRows >= 0 && raw.Rows != expectedRows) throw new InvalidDataException($"Tensor {wName} rows {raw.Rows} != {expectedRows}.");
            if (expectedCols >= 0 && raw.Cols != expectedCols) throw new InvalidDataException($"Tensor {wName} cols {raw.Cols} != {expectedCols}.");
            if (convKernel > 0 && raw.Cols != convInCh * convKernel)
                throw new InvalidDataException($"Tensor {wName} cols {raw.Cols} != {convInCh}*{convKernel}.");
            int kPad = (raw.Cols + 63) & ~63;
            var w = arena.Take<sbyte>((nuint)(raw.Rows * kPad));
            var sc = arena.Take<float>((nuint)raw.Rows);
            var sums = arena.Take<int>((nuint)raw.Rows);
            used += (long)raw.Rows * kPad + raw.Rows * 8L;
            float[]? transBuf = convKernel > 0 ? new float[raw.Cols] : null;
            for (int r = 0; r < raw.Rows; r++)
            {
                int srcBase = r * raw.Cols;
                int dstBase = r * kPad;
                if (transBuf != null)
                {
                    for (int k = 0; k < convKernel; k++)
                    for (int c = 0; c < convInCh; c++)
                        transBuf[k * convInCh + c] = raw.Data[srcBase + c * convKernel + k];
                }
                ReadOnlySpan<float> src = transBuf != null ? transBuf : raw.Data.AsSpan(srcBase, raw.Cols);
                float maxAbs = 0f;
                for (int c = 0; c < raw.Cols; c++)
                {
                    float a = Math.Abs(src[c]);
                    if (a > maxAbs) maxAbs = a;
                }
                if (maxAbs > 1e-12f)
                {
                    float scale = maxAbs / 63f;
                    float inv = 63f / maxAbs;
                    sc[r] = scale;
                    int sum = 0;
                    for (int c = 0; c < raw.Cols; c++)
                    {
                        int q = (int)Math.Round(src[c] * inv, MidpointRounding.ToEven);
                        if (q > 63) q = 63;
                        else if (q < -63) q = -63;
                        w[dstBase + c] = (sbyte)q;
                        sum += q;
                    }
                    sums[r] = sum;
                }
            }
            float* bias = hasBias ? GetFloats(prefix + ".b", 1, raw.Rows) : null;
            return new QuantLinear
            {
                Rows = raw.Rows,
                Cols = raw.Cols,
                KPad = kPad,
                Weights = w,
                Scales = sc,
                RowSums = sums,
                Bias = bias,
            };
        }

        ConvNeXtBlock GetConvNeXt(string prefix, int dim, int hidden, int kernel, int dilation, bool withEma)
        {
            string dwName = prefix + ".dw.w";
            if (!t.TryGetValue(dwName, out var dwRaw)) throw new InvalidDataException($"PDN5 model is missing tensor {dwName}.");
            if (dwRaw.Rows != dim || dwRaw.Cols != kernel) throw new InvalidDataException($"Tensor {dwName} shape {dwRaw.Rows}x{dwRaw.Cols} != {dim}x{kernel}.");
            var dwT = arena.TakeUncleared<float>((nuint)(kernel * dim));
            used += (long)kernel * dim * 4L;
            for (int c = 0; c < dim; c++)
            for (int j = 0; j < kernel; j++)
                dwT[j * dim + c] = dwRaw.Data[c * kernel + j];
            var blk = new ConvNeXtBlock
            {
                Dim = dim,
                Hidden = hidden,
                Kernel = kernel,
                Dilation = dilation,
                DwW = dwT,
                DwB = GetFloats(prefix + ".dw.b", 1, dim),
                HasEma = withEma,
                Ln = GetLn(prefix + ".ln", dim),
                Pw1 = GetQuantLinear(prefix + ".pw1", true, hidden, dim),
                Pw2 = GetQuantLinear(prefix + ".pw2", true, dim, hidden),
            };
            if (withEma)
            {
                int half = dim / 2;
                blk.EmaAf = GetFloats(prefix + ".ema.af", 1, half);
                blk.EmaAb = GetFloats(prefix + ".ema.ab", 1, half);
                blk.EmaSc = GetFloats(prefix + ".ema.sc", 1, dim);
            }
            return blk;
        }

        try
        {
            Emb = GetFloats("e.emb", Vocab, EncDim);
            EncLn0 = GetLn("e.ln0", EncDim);
            EncBlockWeights = new ConvNeXtBlock[EncBlocks];
            for (int b = 0; b < EncBlocks; b++)
            {
                int dil = icfg.Length > 25 + b && icfg[25 + b] > 0 ? icfg[25 + b] : 1;
                EncBlockWeights[b] = GetConvNeXt($"e.b{b}", EncDim, EncHidden, EncKernel, dil, HasEma);
            }
            if (HasRa)
            {
                var ra = new RaBlock
                {
                    Ln1 = GetLn("e.ra.ln1", EncDim),
                    Qkv = GetQuantLinear("e.ra.qkv", true, 3 * EncDim, EncDim),
                    Out = GetQuantLinear("e.ra.o", true, EncDim, EncDim),
                    Ln2 = GetLn("e.ra.ln2", EncDim),
                    Pw1 = GetQuantLinear("e.ra.pw1", true, expectedCols: EncDim),
                };
                ra.Pw2 = GetQuantLinear("e.ra.pw2", true, EncDim, ra.Pw1.Rows);
                EncRa = ra;
                int halfHead = headDim / 2;
                RopeInvFreq = arena.TakeUncleared<float>((nuint)halfHead);
                used += halfHead * 4L;
                for (int j = 0; j < halfHead; j++)
                    RopeInvFreq[j] = (float)Math.Exp(-Math.Log(10000.0) * (2.0 * j) / headDim);
            }
            EncNorm = GetLn("e.norm", EncDim);
            DurationBlock = GetConvNeXt("u", EncDim, UHidden, UKernel, 1, false);
            DurationProj = GetFloatLinear("u.proj", MaxDur, EncDim);

            AcousticL1 = GetQuantLinear("a.l1", true, expectedCols: EncDim);
            int aMid = AcousticL1.Rows;
            AcousticL2 = GetQuantLinear("a.l2", true, -1, aMid);
            int aDim = AcousticL2.Rows;

            if (!t.TryGetValue("f.in.w", out var fInRaw)) throw new InvalidDataException("PDN5 model is missing tensor f.in.w.");
            int expectedFInCols = EncDim * 2 + 3;
            if (fInRaw.Rows != FDim || fInRaw.Cols != expectedFInCols)
                throw new InvalidDataException($"Tensor f.in.w shape {fInRaw.Rows}x{fInRaw.Cols} != {FDim}x{expectedFInCols}.");
            FInTokW = arena.TakeUncleared<float>((nuint)(FDim * EncDim));
            FInMeanW = arena.TakeUncleared<float>((nuint)(FDim * EncDim));
            FInPosW = arena.TakeUncleared<float>((nuint)(FDim * 3));
            used += (long)FDim * expectedFInCols * 4L;
            for (int r = 0; r < FDim; r++)
            {
                int src = r * expectedFInCols;
                for (int c = 0; c < EncDim; c++) FInTokW[r * EncDim + c] = fInRaw.Data[src + c];
                for (int c = 0; c < EncDim; c++) FInMeanW[r * EncDim + c] = fInRaw.Data[src + EncDim + c];
                FInPosW[r * 3] = fInRaw.Data[src + EncDim * 2];
                FInPosW[r * 3 + 1] = fInRaw.Data[src + EncDim * 2 + 1];
                FInPosW[r * 3 + 2] = fInRaw.Data[src + EncDim * 2 + 2];
            }
            FInB = GetFloats("f.in.b", 1, FDim);

            FBlockWeights = new ConvNeXtBlock[FBlocks];
            for (int b = 0; b < FBlocks; b++)
            {
                int dil = icfg.Length > 33 + b && icfg[33 + b] > 0 ? icfg[33 + b] : 1;
                FBlockWeights[b] = GetConvNeXt($"f.b{b}", FDim, FHidden, FKernel, dil, false);
            }
            FFn0 = GetConvNeXt("f.fn", FDim, FFnHidden, FKernel, 1, false);
            FFn1 = GetConvNeXt("f.fn1", FDim, FFnHidden, FKernel, FFn1Dilation, false);
            FFnNorm = GetLn("f.fn.n", FDim);
            FFnProj = GetFloatLinear("f.fn.p", 4, FDim);

            TrF0W = GetFloats("tr.f0.w", 1, 3);
            TrF0B = GetFloats("tr.f0.b", 1, 1)[0];
            TrNW = GetFloats("tr.n.w", 1, 3);
            TrNB = GetFloats("tr.n.b", 1, 1)[0];
            TrAres = GetQuantLinear("tr.ares", true, -1, aDim);

            TrunkBlocks = new TrunkBlock[3];
            for (int b = 0; b < 3; b++)
            {
                string p = $"tr.b{b}";
                int expectedInCh = b == 0 ? aDim + 2 : TrunkBlocks[b - 1].OutCh + TrAres.Rows + 2;
                var sc = GetQuantLinear(p + ".sc", false, expectedCols: expectedInCh);
                int inCh = sc.Cols;
                var c1 = GetQuantLinear(p + ".c1", true, sc.Rows, -1, inCh, 3);
                int outCh = c1.Rows;
                if (b == 2 && outCh != TrOutDim)
                    throw new InvalidDataException($"Tensor {p}.c1.w rows {outCh} != trunk output {TrOutDim}.");
                var c2 = GetQuantLinear(p + ".c2", true, outCh, -1, outCh, 3);
                var tb = new TrunkBlock
                {
                    InCh = inCh,
                    OutCh = outCh,
                    N1A = GetFloats(p + ".n1.a", 1, inCh),
                    N1B = GetFloats(p + ".n1.b", 1, inCh),
                    HasUpsample = b == 2,
                    C1 = c1,
                    C2 = c2,
                    Sc = sc,
                };
                if (b == 2)
                {
                    tb.UpW = GetFloats(p + ".pw", inCh, 3);
                    tb.UpB = GetFloats(p + ".pb", 1, inCh);
                }
                TrunkBlocks[b] = tb;
            }

            HeadInp = GetQuantLinear("h.inp", true, HDim, TrOutDim * HInpK, TrOutDim, HInpK);
            HeadN0 = GetLn("h.n0", HDim);
            HeadBlockWeights = new ConvNeXtBlock[HBlocks];
            for (int b = 0; b < HBlocks; b++)
                HeadBlockWeights[b] = GetConvNeXt($"h.b{b}", HDim, HHidden, HBlkK, 1, false);
            HeadN1 = GetLn("h.n1", HDim);
            HeadOut = GetQuantLinear("h.out", true, 2 * OutChannels, HDim);

            Vocoder = BuildVocoderTables(ref used);
            WeightBytes = used;
        }
        catch
        {
            arena.Free();
            arena = default;
            throw;
        }
    }

    Fft300Tables BuildVocoderTables(ref long used)
    {
        var tbl = new Fft300Tables
        {
            Tw150Re = arena.TakeUncleared<float>(120),
            Tw150Im = arena.TakeUncleared<float>(120),
            Tw30Re = arena.TakeUncleared<float>(24),
            Tw30Im = arena.TakeUncleared<float>(24),
            SplitRe = arena.TakeUncleared<float>(Bins),
            SplitIm = arena.TakeUncleared<float>(Bins),
            AnaWin = arena.TakeUncleared<float>(FftSize),
            SynWin = arena.TakeUncleared<float>(FftSize),
            MelIdx = arena.TakeUncleared<int>(Bins),
            MelFrac = arena.TakeUncleared<float>(Bins),
        };
        used += (120 * 2 + 24 * 2 + Bins * 2 + FftSize * 2 + Bins * 2) * 4L;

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
        for (int k = 0; k < Bins; k++)
        {
            double a = -2.0 * Math.PI * k / FftSize;
            tbl.SplitRe[k] = (float)Math.Cos(a);
            tbl.SplitIm[k] = (float)Math.Sin(a);
        }
        for (int i = 0; i < FftSize; i++)
        {
            double hann = 0.5 * (1.0 - Math.Cos(2.0 * Math.PI * i / FftSize));
            float w = (float)Math.Sqrt(hann > 0.0 ? hann : 0.0);
            tbl.AnaWin[i] = w;
            tbl.SynWin[i] = w;
        }
        double melMax = Math.Log(1.0 + 12000.0 / 700.0);
        for (int k = 0; k < Bins; k++)
        {
            double pos = (NMel - 1) * Math.Log(1.0 + k * 80.0 / 700.0) / melMax;
            int idx = (int)Math.Floor(pos);
            if (idx < 0) idx = 0;
            if (idx > NMel - 2) idx = NMel - 2;
            float frac = (float)(pos - idx);
            if (frac < 0f) frac = 0f;
            else if (frac > 1f) frac = 1f;
            tbl.MelIdx[k] = idx;
            tbl.MelFrac[k] = frac;
        }
        return tbl;
    }

    internal static float F16ToF32(ushort h)
    {
        uint sign = (uint)(h & 0x8000) << 16;
        int exp = (h >> 10) & 0x1F;
        uint frac = (uint)(h & 0x03FF);
        if (exp == 0)
        {
            if (frac == 0) return BitConverter.Int32BitsToSingle(unchecked((int)sign));
            while ((frac & 0x0400) == 0)
            {
                frac <<= 1;
                exp--;
            }
            exp++;
            frac &= 0x03FF;
            uint bits = sign | ((uint)(exp + 112) << 23) | (frac << 13);
            return BitConverter.Int32BitsToSingle(unchecked((int)bits));
        }
        if (exp == 31)
        {
            uint bits = sign | 0x7F800000u | (frac << 13);
            return BitConverter.Int32BitsToSingle(unchecked((int)bits));
        }
        uint norm = sign | ((uint)(exp + 112) << 23) | (frac << 13);
        return BitConverter.Int32BitsToSingle(unchecked((int)norm));
    }

    static ushort ReadU16(ReadOnlySpan<byte> b, int off) => (ushort)(b[off] | (b[off + 1] << 8));

    static float ReadF32(ReadOnlySpan<byte> b, int off)
    {
        int v = b[off] | (b[off + 1] << 8) | (b[off + 2] << 16) | (b[off + 3] << 24);
        return BitConverter.Int32BitsToSingle(v);
    }

    static ushort[] ReadU16Array(ReadOnlySpan<byte> b, int off, int count)
    {
        var arr = new ushort[count];
        for (int i = 0; i < count; i++) arr[i] = ReadU16(b, off + i * 2);
        return arr;
    }

    static ushort[] UnsplitU16(ReadOnlySpan<byte> b, int off, int count)
    {
        var arr = new ushort[count];
        int hi = off + count;
        for (int i = 0; i < count; i++) arr[i] = (ushort)(b[off + i] | (b[hi + i] << 8));
        return arr;
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        if (arena.Base != null)
        {
            arena.Free();
            arena = default;
        }
    }
}

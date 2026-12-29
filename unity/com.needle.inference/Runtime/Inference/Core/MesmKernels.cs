#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
#define NEEDLE_SIMD
#endif
using System;
using System.Runtime.CompilerServices;
#if NEEDLE_SIMD
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif

namespace Needle;

internal enum MesmPath : byte
{
    Scalar,
    Neon,
    NeonDot,
    Avx2,
    AvxVnni,
    Avx512Bw,
}

internal enum MesmAct : byte
{
    None = 0,
    Gelu = 1,
    LeakyRelu02 = 2,
    Sigmoid = 3,
}

internal static unsafe class MesmKernels
{
#if NEEDLE_SIMD
    public static readonly MesmPath Path = SelectPath();

    static MesmPath SelectPath()
    {
        if (Tiers.Active == CpuTier.Scalar) return MesmPath.Scalar;
        if (Tiers.Active == CpuTier.NeonDot && Dp.IsSupported) return MesmPath.NeonDot;
        if (Tiers.Active is CpuTier.Neon or CpuTier.NeonDot && AdvSimd.IsSupported) return MesmPath.Neon;
        if ((Tiers.Active is CpuTier.Avx512Vnni or CpuTier.Avx512Bw || (Tiers.Detected.Avx512 && Environment.GetEnvironmentVariable("NEEDLE_NOEVEX") == null)) && Avx512BW.IsSupported && Avx512F.IsSupported && Vector512.IsHardwareAccelerated)
            return MesmPath.Avx512Bw;
        if (Tiers.Active is CpuTier.AvxVnni or CpuTier.AvxVnniInt8 && AvxVnni.IsSupported)
            return MesmPath.AvxVnni;
        if (Avx2.IsSupported && Fma.IsSupported) return MesmPath.Avx2;
        return MesmPath.Scalar;
    }
#else
    public static readonly MesmPath Path = MesmPath.Scalar;
#endif

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ApplyAct(float x, MesmAct act) => act switch
    {
        MesmAct.Gelu => 0.5f * x * (1f + VectorMath.Erf(x * 0.7071067811865475f)),
        MesmAct.LeakyRelu02 => x >= 0f ? x : 0.2f * x,
        MesmAct.Sigmoid => 1f / (1f + VectorMath.Exp(-x)),
        _ => x,
    };

    public static void QuantizeU8(float* x, int lda, int rows, int cols, int kPad, byte* q, float* scales, int* zps)
    {
        for (int r = 0; r < rows; r++)
            QuantizeRowU8(x + r * lda, cols, kPad, q + r * kPad, out scales[r], out zps[r]);
    }

    public static void QuantizeIm2ColU8(float* x, int totalFrames, int frameStart, int outFrames, int ch, int kernel, int kPad, byte* q, float* scales, int* zps)
    {
        int half = kernel >> 1;
        int cols = kernel * ch;
        float* rowBuf = stackalloc float[cols <= 1024 ? cols : 0];
        bool heap = cols > 1024;
        float[]? tmp = heap ? new float[cols] : null;
        fixed (float* pTmp = tmp)
        {
            float* buf = heap ? pTmp : rowBuf;
            for (int i = 0; i < outFrames; i++)
            {
                int t = frameStart + i;
                int start = t - half;
                if (start >= 0 && start + kernel <= totalFrames)
                {
                    QuantizeRowU8(x + start * ch, cols, kPad, q + i * kPad, out scales[i], out zps[i]);
                    continue;
                }
                for (int kj = 0; kj < kernel; kj++)
                {
                    int ti = start + kj;
                    float* dst = buf + kj * ch;
                    if ((uint)ti < (uint)totalFrames)
                        Buffer.MemoryCopy(x + ti * ch, dst, ch * 4, ch * 4);
                    else
                        Mem.Clear((byte*)dst, (nuint)(ch * 4));
                }
                QuantizeRowU8(buf, cols, kPad, q + i * kPad, out scales[i], out zps[i]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void QuantizeRowU8(float* src, int cols, int kPad, byte* dst, out float scale, out int zp)
    {
        float lo = 0f;
        float hi = 0f;
        int c = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && cols >= 16)
        {
            var vmin = Vector512<float>.Zero;
            var vmax = Vector512<float>.Zero;
            for (; c + 16 <= cols; c += 16)
            {
                var v = Vector512.Load(src + c);
                vmin = Avx512F.Min(vmin, v);
                vmax = Avx512F.Max(vmax, v);
            }
            var lo256 = Avx.Min(vmin.GetLower(), vmin.GetUpper());
            var hi256 = Avx.Max(vmax.GetLower(), vmax.GetUpper());
            var lo128 = Sse.Min(lo256.GetLower(), lo256.GetUpper());
            var hi128 = Sse.Max(hi256.GetLower(), hi256.GetUpper());
            lo128 = Sse.Min(lo128, Sse.Shuffle(lo128, lo128, 0b_01_00_11_10));
            lo128 = Sse.Min(lo128, Sse.Shuffle(lo128, lo128, 0b_10_11_00_01));
            hi128 = Sse.Max(hi128, Sse.Shuffle(hi128, hi128, 0b_01_00_11_10));
            hi128 = Sse.Max(hi128, Sse.Shuffle(hi128, hi128, 0b_10_11_00_01));
            lo = lo128.ToScalar();
            hi = hi128.ToScalar();
        }
        else if (Path >= MesmPath.Avx2 && cols >= 8)
        {
            var vmin = Vector256<float>.Zero;
            var vmax = Vector256<float>.Zero;
            for (; c + 8 <= cols; c += 8)
            {
                var v = Avx.LoadVector256(src + c);
                vmin = Avx.Min(vmin, v);
                vmax = Avx.Max(vmax, v);
            }
            var lo128 = Sse.Min(vmin.GetLower(), vmin.GetUpper());
            var hi128 = Sse.Max(vmax.GetLower(), vmax.GetUpper());
            lo128 = Sse.Min(lo128, Sse.Shuffle(lo128, lo128, 0b_01_00_11_10));
            lo128 = Sse.Min(lo128, Sse.Shuffle(lo128, lo128, 0b_10_11_00_01));
            hi128 = Sse.Max(hi128, Sse.Shuffle(hi128, hi128, 0b_01_00_11_10));
            hi128 = Sse.Max(hi128, Sse.Shuffle(hi128, hi128, 0b_10_11_00_01));
            lo = lo128.ToScalar();
            hi = hi128.ToScalar();
        }
        else if (Path is MesmPath.Neon or MesmPath.NeonDot && cols >= 4)
        {
            var vmin = Vector128<float>.Zero;
            var vmax = Vector128<float>.Zero;
            for (; c + 4 <= cols; c += 4)
            {
                var v = Vector128.Load(src + c);
                vmin = Vector128.Min(vmin, v);
                vmax = Vector128.Max(vmax, v);
            }
            for (int l = 0; l < 4; l++)
            {
                float lv = vmin.GetElement(l);
                float hv = vmax.GetElement(l);
                if (lv < lo) lo = lv;
                if (hv > hi) hi = hv;
            }
        }
#endif
        for (; c < cols; c++)
        {
            float v = src[c];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        float range = hi - lo;
        if (range <= 0f)
        {
            scale = 1f;
            zp = 0;
            Mem.Clear(dst, (nuint)kPad);
            return;
        }
        scale = range / 255f;
        float invScale = 255f / range;
        int z = (int)Math.Round(-lo * invScale, MidpointRounding.ToEven);
        zp = z < 0 ? 0 : z > 255 ? 255 : z;

        c = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && cols >= 16)
        {
            var vlo = Vector512.Create(lo);
            var vinv = Vector512.Create(invScale);
            var vzero = Vector512<int>.Zero;
            var v255 = Vector512.Create(255);
            for (; c + 16 <= cols; c += 16)
            {
                var v = (Vector512.Load(src + c) - vlo) * vinv;
                var iv = Avx512F.ConvertToVector512Int32(v);
                iv = Avx512F.Min(Avx512F.Max(iv, vzero), v255);
                Avx512F.ConvertToVector128Byte(iv).Store(dst + c);
            }
        }
        else if (Path >= MesmPath.Avx2 && cols >= 8)
        {
            var vlo = Vector256.Create(lo);
            var vinv = Vector256.Create(invScale);
            var vzero = Vector256<int>.Zero;
            var v255 = Vector256.Create(255);
            for (; c + 8 <= cols; c += 8)
            {
                var v = (Avx.LoadVector256(src + c) - vlo) * vinv;
                var iv = Avx.ConvertToVector256Int32(v);
                iv = Avx2.Min(Avx2.Max(iv, vzero), v255);
                var p16 = Avx2.PackUnsignedSaturate(iv.GetLower(), iv.GetUpper()).AsInt16();
                var p8 = Sse2.PackUnsignedSaturate(p16, p16);
                Unsafe.WriteUnaligned(dst + c, p8.AsUInt64().ToScalar());
            }
        }
#endif
        for (; c < cols; c++)
        {
            int iv = (int)Math.Round((src[c] - lo) * invScale, MidpointRounding.ToEven);
            dst[c] = (byte)(iv < 0 ? 0 : iv > 255 ? 255 : iv);
        }
        for (; c < kPad; c++) dst[c] = 0;
    }

    public static void QuantLinearGemm(
        byte* qx, float* xScales, int* xZps, int rows,
        in MesmModel.QuantLinear lin,
        float* y, int ldy, MesmAct act, bool accumulate)
    {
        int n = lin.Rows;
        int kPad = lin.KPad;
        sbyte* qw = lin.Weights;
        float* wScales = lin.Scales;
        int* wSums = lin.RowSums;
        float* bias = lin.Bias;

#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw)
        {
            GemmAvx512Bw(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
            return;
        }
        if (Path == MesmPath.AvxVnni)
        {
            GemmAvxVnni(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
            return;
        }
        if (Path == MesmPath.Avx2)
        {
            GemmAvx2(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
            return;
        }
        if (Path == MesmPath.NeonDot)
        {
            GemmNeonDot(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
            return;
        }
        if (Path == MesmPath.Neon)
        {
            GemmNeon(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
            return;
        }
#endif
        GemmScalar(qx, xScales, xZps, rows, qw, wScales, wSums, bias, n, kPad, y, ldy, act, accumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreOut(float* y, int ldy, int r, int c, int acc, int zp, int wSum, float xScale, float wScale, float* bias, MesmAct act, bool accumulate)
    {
        float v = (acc - zp * wSum) * (xScale * wScale);
        if (bias != null) v += bias[c];
        v = ApplyAct(v, act);
        float* dst = y + r * ldy + c;
        if (accumulate) *dst += v;
        else *dst = v;
    }

    static void GemmScalar(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        for (int r = 0; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            float xs = xScales[r];
            int zp = xZps[r];
            for (int c = 0; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                int acc = 0;
                for (int k = 0; k < kPad; k++) acc += xr[k] * wc[k];
                StoreOut(y, ldy, r, c, acc, zp, wSums[c], xs, wScales[c], bias, act, accumulate);
            }
        }
    }

#if NEEDLE_SIMD
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> HSum4(Vector256<int> a0, Vector256<int> a1, Vector256<int> a2, Vector256<int> a3)
    {
        var b01 = Avx2.HorizontalAdd(a0, a1);
        var b23 = Avx2.HorizontalAdd(a2, a3);
        var c = Avx2.HorizontalAdd(b01, b23);
        return Sse2.Add(c.GetLower(), c.GetUpper());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> HSum4(Vector512<int> v0, Vector512<int> v1, Vector512<int> v2, Vector512<int> v3) =>
        HSum4(
            Avx2.Add(v0.GetLower(), v0.GetUpper()),
            Avx2.Add(v1.GetLower(), v1.GetUpper()),
            Avx2.Add(v2.GetLower(), v2.GetUpper()),
            Avx2.Add(v3.GetLower(), v3.GetUpper()));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store4Preloaded(float* dst, Vector128<int> acc4, int zp, float xs, Vector128<int> wSums, Vector128<float> wScales, Vector128<float> bias, MesmAct act, bool accumulate)
    {
        var diff = Sse2.Subtract(acc4, Vector128.Create(zp) * wSums);
        var v = Sse.Add(Sse.Multiply(Sse2.ConvertToVector128Single(diff), Sse.Multiply(Vector128.Create(xs), wScales)), bias);
        if (accumulate)
        {
            if (act != MesmAct.None)
            {
                dst[0] += ApplyAct(v.GetElement(0), act);
                dst[1] += ApplyAct(v.GetElement(1), act);
                dst[2] += ApplyAct(v.GetElement(2), act);
                dst[3] += ApplyAct(v.GetElement(3), act);
                return;
            }
            v = Sse.Add(v, Sse.LoadVector128(dst));
        }
        Sse.Store(dst, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store4(float* dst, Vector128<int> acc4, int zp, float xs, int* wSums, float* wScales, float* bias, MesmAct act, bool accumulate) =>
        Store4Preloaded(dst, acc4, zp, xs, Sse2.LoadVector128(wSums), Sse.LoadVector128(wScales), bias != null ? Sse.LoadVector128(bias) : Vector128<float>.Zero, act, accumulate);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector512<float> Gelu512(Vector512<float> x)
    {
        var cx = Avx512F.Min(Avx512F.Max(x * Vector512.Create(0.7071067811865475f), Vector512.Create(-4f)), Vector512.Create(4f));
        var x2 = cx * cx;
        var p = Avx512F.FusedMultiplyAdd(x2, Vector512.Create(-2.72614225801306e-10f), Vector512.Create(2.77068142495902e-08f));
        p = Avx512F.FusedMultiplyAdd(p, x2, Vector512.Create(-2.10102402082508e-06f));
        p = Avx512F.FusedMultiplyAdd(p, x2, Vector512.Create(-5.69250639462346e-05f));
        p = Avx512F.FusedMultiplyAdd(p, x2, Vector512.Create(-7.34990630326855e-04f));
        p = Avx512F.FusedMultiplyAdd(p, x2, Vector512.Create(-2.95459980854025e-03f));
        p = Avx512F.FusedMultiplyAdd(p, x2, Vector512.Create(-1.60960333262415e-02f));
        p *= cx;
        var q = Avx512F.FusedMultiplyAdd(x2, Vector512.Create(-1.45660718464996e-05f), Vector512.Create(-2.13374055278905e-04f));
        q = Avx512F.FusedMultiplyAdd(q, x2, Vector512.Create(-1.68282697438203e-03f));
        q = Avx512F.FusedMultiplyAdd(q, x2, Vector512.Create(-7.37332916720468e-03f));
        q = Avx512F.FusedMultiplyAdd(q, x2, Vector512.Create(-1.42647390514189e-02f));
        var erf = p / q;
        return x * Vector512.Create(0.5f) * (Vector512<float>.One + erf);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector256<float> Gelu256(Vector256<float> x)
    {
        var cx = Avx.Min(Avx.Max(x * Vector256.Create(0.7071067811865475f), Vector256.Create(-4f)), Vector256.Create(4f));
        var x2 = cx * cx;
        var p = Fma.MultiplyAdd(x2, Vector256.Create(-2.72614225801306e-10f), Vector256.Create(2.77068142495902e-08f));
        p = Fma.MultiplyAdd(p, x2, Vector256.Create(-2.10102402082508e-06f));
        p = Fma.MultiplyAdd(p, x2, Vector256.Create(-5.69250639462346e-05f));
        p = Fma.MultiplyAdd(p, x2, Vector256.Create(-7.34990630326855e-04f));
        p = Fma.MultiplyAdd(p, x2, Vector256.Create(-2.95459980854025e-03f));
        p = Fma.MultiplyAdd(p, x2, Vector256.Create(-1.60960333262415e-02f));
        p *= cx;
        var q = Fma.MultiplyAdd(x2, Vector256.Create(-1.45660718464996e-05f), Vector256.Create(-2.13374055278905e-04f));
        q = Fma.MultiplyAdd(q, x2, Vector256.Create(-1.68282697438203e-03f));
        q = Fma.MultiplyAdd(q, x2, Vector256.Create(-7.37332916720468e-03f));
        q = Fma.MultiplyAdd(q, x2, Vector256.Create(-1.42647390514189e-02f));
        var erf = p / q;
        return x * Vector256.Create(0.5f) * (Vector256<float>.One + erf);
    }

    static void ApplyActMatrix(float* y, int rows, int cols, int ldy, MesmAct act)
    {
        if (act == MesmAct.None) return;
        for (int r = 0; r < rows; r++)
        {
            float* row = y + r * ldy;
            int c = 0;
            if (act == MesmAct.Gelu)
            {
                if (Path == MesmPath.Avx512Bw)
                {
                    for (; c + 16 <= cols; c += 16)
                        Gelu512(Vector512.Load(row + c)).Store(row + c);
                }
                if (Path >= MesmPath.Avx2)
                {
                    for (; c + 8 <= cols; c += 8)
                        Avx.Store(row + c, Gelu256(Avx.LoadVector256(row + c)));
                }
            }
            else if (act == MesmAct.LeakyRelu02)
            {
                if (Path == MesmPath.Avx512Bw)
                {
                    var vp = Vector512.Create(0.2f);
                    for (; c + 16 <= cols; c += 16)
                    {
                        var v = Vector512.Load(row + c);
                        Avx512F.Max(v, v * vp).Store(row + c);
                    }
                }
                if (Path >= MesmPath.Avx2)
                {
                    var vp = Vector256.Create(0.2f);
                    for (; c + 8 <= cols; c += 8)
                    {
                        var v = Avx.LoadVector256(row + c);
                        Avx.Store(row + c, Avx.Max(v, v * vp));
                    }
                }
            }
            for (; c < cols; c++) row[c] = ApplyAct(row[c], act);
        }
    }

    static void GemmAvx512Bw(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        var ones = Vector512.Create((short)1);
        int r = 0;
        for (; r + 4 <= rows; r += 4)
        {
            byte* x0 = qx + r * kPad;
            byte* x1 = x0 + kPad;
            byte* x2 = x1 + kPad;
            byte* x3 = x2 + kPad;
            int zp0 = xZps[r], zp1 = xZps[r + 1], zp2 = xZps[r + 2], zp3 = xZps[r + 3];
            float xs0 = xScales[r], xs1 = xScales[r + 1], xs2 = xScales[r + 2], xs3 = xScales[r + 3];
            float* y0 = y + r * ldy;
            float* y1 = y0 + ldy;
            float* y2 = y1 + ldy;
            float* y3 = y2 + ldy;
            int c = 0;
            for (; c + 4 <= n; c += 4)
            {
                sbyte* w0 = qw + c * kPad;
                sbyte* w1 = w0 + kPad;
                sbyte* w2 = w1 + kPad;
                sbyte* w3 = w2 + kPad;
                Vector512<int> a00 = default, a01 = default, a02 = default, a03 = default;
                Vector512<int> a10 = default, a11 = default, a12 = default, a13 = default;
                Vector512<int> a20 = default, a21 = default, a22 = default, a23 = default;
                Vector512<int> a30 = default, a31 = default, a32 = default, a33 = default;
                for (int k = 0; k < kPad; k += 64)
                {
                    var xv0 = Vector512.Load(x0 + k);
                    var xv1 = Vector512.Load(x1 + k);
                    var xv2 = Vector512.Load(x2 + k);
                    var xv3 = Vector512.Load(x3 + k);
                    var wv0 = Vector512.Load(w0 + k);
                    var wv1 = Vector512.Load(w1 + k);
                    var wv2 = Vector512.Load(w2 + k);
                    var wv3 = Vector512.Load(w3 + k);

                    a00 = Avx512F.Add(a00, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv0, wv0), ones));
                    a01 = Avx512F.Add(a01, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv0, wv1), ones));
                    a02 = Avx512F.Add(a02, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv0, wv2), ones));
                    a03 = Avx512F.Add(a03, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv0, wv3), ones));

                    a10 = Avx512F.Add(a10, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv1, wv0), ones));
                    a11 = Avx512F.Add(a11, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv1, wv1), ones));
                    a12 = Avx512F.Add(a12, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv1, wv2), ones));
                    a13 = Avx512F.Add(a13, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv1, wv3), ones));

                    a20 = Avx512F.Add(a20, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv2, wv0), ones));
                    a21 = Avx512F.Add(a21, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv2, wv1), ones));
                    a22 = Avx512F.Add(a22, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv2, wv2), ones));
                    a23 = Avx512F.Add(a23, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv2, wv3), ones));

                    a30 = Avx512F.Add(a30, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv3, wv0), ones));
                    a31 = Avx512F.Add(a31, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv3, wv1), ones));
                    a32 = Avx512F.Add(a32, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv3, wv2), ones));
                    a33 = Avx512F.Add(a33, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv3, wv3), ones));
                }
                var ws = Sse2.LoadVector128(wSums + c);
                var wsc = Sse.LoadVector128(wScales + c);
                var bv = bias != null ? Sse.LoadVector128(bias + c) : Vector128<float>.Zero;
                Store4Preloaded(y0 + c, HSum4(a00, a01, a02, a03), zp0, xs0, ws, wsc, bv, act, accumulate);
                Store4Preloaded(y1 + c, HSum4(a10, a11, a12, a13), zp1, xs1, ws, wsc, bv, act, accumulate);
                Store4Preloaded(y2 + c, HSum4(a20, a21, a22, a23), zp2, xs2, ws, wsc, bv, act, accumulate);
                Store4Preloaded(y3 + c, HSum4(a30, a31, a32, a33), zp3, xs3, ws, wsc, bv, act, accumulate);
            }
            for (; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector512<int> a0 = default, a1 = default, a2 = default, a3 = default;
                for (int k = 0; k < kPad; k += 64)
                {
                    var wv = Vector512.Load(wc + k);
                    a0 = Avx512F.Add(a0, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(Vector512.Load(x0 + k), wv), ones));
                    a1 = Avx512F.Add(a1, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(Vector512.Load(x1 + k), wv), ones));
                    a2 = Avx512F.Add(a2, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(Vector512.Load(x2 + k), wv), ones));
                    a3 = Avx512F.Add(a3, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(Vector512.Load(x3 + k), wv), ones));
                }
                StoreOut(y, ldy, r, c, Vector512.Sum(a0), zp0, wSums[c], xs0, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
                StoreOut(y, ldy, r + 1, c, Vector512.Sum(a1), zp1, wSums[c], xs1, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
                StoreOut(y, ldy, r + 2, c, Vector512.Sum(a2), zp2, wSums[c], xs2, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
                StoreOut(y, ldy, r + 3, c, Vector512.Sum(a3), zp3, wSums[c], xs3, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        for (; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            float xs = xScales[r];
            int zp = xZps[r];
            float* yr = y + r * ldy;
            int c = 0;
            for (; c + 4 <= n; c += 4)
            {
                sbyte* w0 = qw + c * kPad;
                sbyte* w1 = w0 + kPad;
                sbyte* w2 = w1 + kPad;
                sbyte* w3 = w2 + kPad;
                Vector512<int> a0 = default, a1 = default, a2 = default, a3 = default;
                for (int k = 0; k < kPad; k += 64)
                {
                    var xv = Vector512.Load(xr + k);
                    a0 = Avx512F.Add(a0, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv, Vector512.Load(w0 + k)), ones));
                    a1 = Avx512F.Add(a1, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv, Vector512.Load(w1 + k)), ones));
                    a2 = Avx512F.Add(a2, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv, Vector512.Load(w2 + k)), ones));
                    a3 = Avx512F.Add(a3, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(xv, Vector512.Load(w3 + k)), ones));
                }
                Store4(yr + c, HSum4(a0, a1, a2, a3), zp, xs, wSums + c, wScales + c, bias != null ? bias + c : null, act, accumulate);
            }
            for (; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector512<int> acc = default;
                for (int k = 0; k < kPad; k += 64)
                    acc = Avx512F.Add(acc, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(Vector512.Load(xr + k), Vector512.Load(wc + k)), ones));
                StoreOut(y, ldy, r, c, Vector512.Sum(acc), zp, wSums[c], xs, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        if (!accumulate) ApplyActMatrix(y, rows, n, ldy, act);
    }

    static void GemmAvxVnni(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        int r = 0;
        for (; r + 2 <= rows; r += 2)
        {
            byte* x0 = qx + r * kPad;
            byte* x1 = x0 + kPad;
            int zp0 = xZps[r], zp1 = xZps[r + 1];
            float xs0 = xScales[r], xs1 = xScales[r + 1];
            float* y0 = y + r * ldy;
            float* y1 = y0 + ldy;
            int c = 0;
            for (; c + 4 <= n; c += 4)
            {
                sbyte* w0 = qw + c * kPad;
                sbyte* w1 = w0 + kPad;
                sbyte* w2 = w1 + kPad;
                sbyte* w3 = w2 + kPad;
                Vector256<int> a00 = default, a01 = default, a02 = default, a03 = default;
                Vector256<int> a10 = default, a11 = default, a12 = default, a13 = default;
                for (int k = 0; k < kPad; k += 32)
                {
                    var xv0 = Avx.LoadVector256(x0 + k);
                    var xv1 = Avx.LoadVector256(x1 + k);
                    var wv0 = Avx.LoadVector256(w0 + k);
                    var wv1 = Avx.LoadVector256(w1 + k);
                    var wv2 = Avx.LoadVector256(w2 + k);
                    var wv3 = Avx.LoadVector256(w3 + k);
                    a00 = AvxVnni.MultiplyWideningAndAdd(a00, xv0, wv0);
                    a01 = AvxVnni.MultiplyWideningAndAdd(a01, xv0, wv1);
                    a02 = AvxVnni.MultiplyWideningAndAdd(a02, xv0, wv2);
                    a03 = AvxVnni.MultiplyWideningAndAdd(a03, xv0, wv3);
                    a10 = AvxVnni.MultiplyWideningAndAdd(a10, xv1, wv0);
                    a11 = AvxVnni.MultiplyWideningAndAdd(a11, xv1, wv1);
                    a12 = AvxVnni.MultiplyWideningAndAdd(a12, xv1, wv2);
                    a13 = AvxVnni.MultiplyWideningAndAdd(a13, xv1, wv3);
                }
                float* bp = bias != null ? bias + c : null;
                Store4(y0 + c, HSum4(a00, a01, a02, a03), zp0, xs0, wSums + c, wScales + c, bp, act, accumulate);
                Store4(y1 + c, HSum4(a10, a11, a12, a13), zp1, xs1, wSums + c, wScales + c, bp, act, accumulate);
            }
            for (; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector256<int> a0 = default, a1 = default;
                for (int k = 0; k < kPad; k += 32)
                {
                    var wv = Avx.LoadVector256(wc + k);
                    a0 = AvxVnni.MultiplyWideningAndAdd(a0, Avx.LoadVector256(x0 + k), wv);
                    a1 = AvxVnni.MultiplyWideningAndAdd(a1, Avx.LoadVector256(x1 + k), wv);
                }
                StoreOut(y, ldy, r, c, Vector256.Sum(a0), zp0, wSums[c], xs0, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
                StoreOut(y, ldy, r + 1, c, Vector256.Sum(a1), zp1, wSums[c], xs1, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        for (; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            float xs = xScales[r];
            int zp = xZps[r];
            float* yr = y + r * ldy;
            int c = 0;
            for (; c + 4 <= n; c += 4)
            {
                sbyte* w0 = qw + c * kPad;
                sbyte* w1 = w0 + kPad;
                sbyte* w2 = w1 + kPad;
                sbyte* w3 = w2 + kPad;
                Vector256<int> a0 = default, a1 = default, a2 = default, a3 = default;
                for (int k = 0; k < kPad; k += 32)
                {
                    var xv = Avx.LoadVector256(xr + k);
                    a0 = AvxVnni.MultiplyWideningAndAdd(a0, xv, Avx.LoadVector256(w0 + k));
                    a1 = AvxVnni.MultiplyWideningAndAdd(a1, xv, Avx.LoadVector256(w1 + k));
                    a2 = AvxVnni.MultiplyWideningAndAdd(a2, xv, Avx.LoadVector256(w2 + k));
                    a3 = AvxVnni.MultiplyWideningAndAdd(a3, xv, Avx.LoadVector256(w3 + k));
                }
                Store4(yr + c, HSum4(a0, a1, a2, a3), zp, xs, wSums + c, wScales + c, bias != null ? bias + c : null, act, accumulate);
            }
            for (; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector256<int> acc = default;
                for (int k = 0; k < kPad; k += 32)
                    acc = AvxVnni.MultiplyWideningAndAdd(acc, Avx.LoadVector256(xr + k), Avx.LoadVector256(wc + k));
                StoreOut(y, ldy, r, c, Vector256.Sum(acc), zp, wSums[c], xs, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        if (!accumulate) ApplyActMatrix(y, rows, n, ldy, act);
    }

    static void GemmAvx2(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        var ones = Vector256.Create((short)1);
        int r = 0;
        for (; r + 2 <= rows; r += 2)
        {
            byte* x0 = qx + r * kPad;
            byte* x1 = x0 + kPad;
            int zp0 = xZps[r], zp1 = xZps[r + 1];
            float xs0 = xScales[r], xs1 = xScales[r + 1];
            float* y0 = y + r * ldy;
            float* y1 = y0 + ldy;
            int c = 0;
            for (; c + 4 <= n; c += 4)
            {
                sbyte* w0 = qw + c * kPad;
                sbyte* w1 = w0 + kPad;
                sbyte* w2 = w1 + kPad;
                sbyte* w3 = w2 + kPad;
                Vector256<int> a00 = default, a01 = default, a02 = default, a03 = default;
                Vector256<int> a10 = default, a11 = default, a12 = default, a13 = default;
                for (int k = 0; k < kPad; k += 32)
                {
                    var xv0 = Avx.LoadVector256(x0 + k);
                    var xv1 = Avx.LoadVector256(x1 + k);
                    var wv0 = Avx.LoadVector256(w0 + k);
                    var wv1 = Avx.LoadVector256(w1 + k);
                    var wv2 = Avx.LoadVector256(w2 + k);
                    var wv3 = Avx.LoadVector256(w3 + k);
                    a00 = Avx2.Add(a00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv0, wv0), ones));
                    a01 = Avx2.Add(a01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv0, wv1), ones));
                    a02 = Avx2.Add(a02, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv0, wv2), ones));
                    a03 = Avx2.Add(a03, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv0, wv3), ones));
                    a10 = Avx2.Add(a10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv1, wv0), ones));
                    a11 = Avx2.Add(a11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv1, wv1), ones));
                    a12 = Avx2.Add(a12, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv1, wv2), ones));
                    a13 = Avx2.Add(a13, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(xv1, wv3), ones));
                }
                float* bp = bias != null ? bias + c : null;
                Store4(y0 + c, HSum4(a00, a01, a02, a03), zp0, xs0, wSums + c, wScales + c, bp, act, accumulate);
                Store4(y1 + c, HSum4(a10, a11, a12, a13), zp1, xs1, wSums + c, wScales + c, bp, act, accumulate);
            }
            for (; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector256<int> a0 = default, a1 = default;
                for (int k = 0; k < kPad; k += 32)
                {
                    var wv = Avx.LoadVector256(wc + k);
                    a0 = Avx2.Add(a0, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(x0 + k), wv), ones));
                    a1 = Avx2.Add(a1, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(x1 + k), wv), ones));
                }
                StoreOut(y, ldy, r, c, Vector256.Sum(a0), zp0, wSums[c], xs0, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
                StoreOut(y, ldy, r + 1, c, Vector256.Sum(a1), zp1, wSums[c], xs1, wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        for (; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            for (int c = 0; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector256<int> acc = default;
                for (int k = 0; k < kPad; k += 32)
                    acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(xr + k), Avx.LoadVector256(wc + k)), ones));
                StoreOut(y, ldy, r, c, Vector256.Sum(acc), xZps[r], wSums[c], xScales[r], wScales[c], bias, accumulate ? act : MesmAct.None, accumulate);
            }
        }
        if (!accumulate) ApplyActMatrix(y, rows, n, ldy, act);
    }

    static void GemmNeonDot(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        var flip = Vector128.Create((byte)0x80);
        for (int r = 0; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            float xs = xScales[r];
            int zpShift = xZps[r] - 128;
            for (int c = 0; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector128<int> acc = default;
                for (int k = 0; k < kPad; k += 16)
                {
                    var xv = (Vector128.Load(xr + k) ^ flip).AsSByte();
                    var wv = Vector128.Load(wc + k);
                    acc = Dp.DotProduct(acc, xv, wv);
                }
                StoreOut(y, ldy, r, c, Vector128.Sum(acc), zpShift, wSums[c], xs, wScales[c], bias, act, accumulate);
            }
        }
    }

    static void GemmNeon(byte* qx, float* xScales, int* xZps, int rows, sbyte* qw, float* wScales, int* wSums, float* bias, int n, int kPad, float* y, int ldy, MesmAct act, bool accumulate)
    {
        for (int r = 0; r < rows; r++)
        {
            byte* xr = qx + r * kPad;
            float xs = xScales[r];
            int zp = xZps[r];
            for (int c = 0; c < n; c++)
            {
                sbyte* wc = qw + c * kPad;
                Vector128<int> acc = default;
                for (int k = 0; k < kPad; k += 16)
                {
                    var xv = Vector128.Load(xr + k);
                    var wv = Vector128.Load(wc + k);
                    var xlo = AdvSimd.ZeroExtendWideningLower(xv.GetLower()).AsInt16();
                    var xhi = AdvSimd.ZeroExtendWideningUpper(xv).AsInt16();
                    var wlo = AdvSimd.SignExtendWideningLower(wv.GetLower());
                    var whi = AdvSimd.SignExtendWideningUpper(wv);
                    acc = AdvSimd.Add(acc, AdvSimd.MultiplyWideningLower(xlo.GetLower(), wlo.GetLower()));
                    acc = AdvSimd.Add(acc, AdvSimd.MultiplyWideningUpper(xlo, wlo));
                    acc = AdvSimd.Add(acc, AdvSimd.MultiplyWideningLower(xhi.GetLower(), whi.GetLower()));
                    acc = AdvSimd.Add(acc, AdvSimd.MultiplyWideningUpper(xhi, whi));
                }
                StoreOut(y, ldy, r, c, Vector128.Sum(acc), zp, wSums[c], xs, wScales[c], bias, act, accumulate);
            }
        }
    }
#endif

    public static void FloatLinearGemm(float* x, int lda, int rows, in MesmModel.FloatLinear lin, float* y, int ldy, MesmAct act)
    {
        int n = lin.Rows;
        int k = lin.Cols;
        float* w = lin.Weights;
        float* b = lin.Bias;
        for (int r = 0; r < rows; r++)
        {
            float* xr = x + r * lda;
            float* yr = y + r * ldy;
            for (int c = 0; c < n; c++)
            {
                float* wc = w + c * k;
                float s = b[c];
                int i = 0;
#if NEEDLE_SIMD
                if (Path >= MesmPath.Avx2 && k >= 8)
                {
                    var acc = Vector256<float>.Zero;
                    for (; i + 8 <= k; i += 8)
                        acc = Fma.MultiplyAdd(Avx.LoadVector256(xr + i), Avx.LoadVector256(wc + i), acc);
                    s += Vector256.Sum(acc);
                }
#endif
                for (; i < k; i++) s += xr[i] * wc[i];
                yr[c] = ApplyAct(s, act);
            }
        }
    }

    public static void LayerNorm(float* x, int rows, in MesmModel.LayerNormParams ln, float eps, float* y)
    {
        int dim = ln.Dim;
        float invDim = 1f / dim;
        float* g = ln.Gamma;
        float* b = ln.Beta;
        for (int r = 0; r < rows; r++)
        {
            float* xr = x + r * dim;
            float* yr = y + r * dim;
            float sum = 0f;
            int c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && dim >= 16)
            {
                var acc = Vector512<float>.Zero;
                for (; c + 16 <= dim; c += 16) acc += Vector512.Load(xr + c);
                sum = Vector512.Sum(acc);
            }
            else if (Path >= MesmPath.Avx2 && dim >= 8)
            {
                var acc = Vector256<float>.Zero;
                for (; c + 8 <= dim; c += 8) acc += Avx.LoadVector256(xr + c);
                sum = Vector256.Sum(acc);
            }
#endif
            for (; c < dim; c++) sum += xr[c];
            float mean = sum * invDim;
            float varSum = 0f;
            c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && dim >= 16)
            {
                var vm = Vector512.Create(mean);
                var acc = Vector512<float>.Zero;
                for (; c + 16 <= dim; c += 16)
                {
                    var d = Vector512.Load(xr + c) - vm;
                    acc = Avx512F.FusedMultiplyAdd(d, d, acc);
                }
                varSum = Vector512.Sum(acc);
            }
            else if (Path >= MesmPath.Avx2 && dim >= 8)
            {
                var vm = Vector256.Create(mean);
                var acc = Vector256<float>.Zero;
                for (; c + 8 <= dim; c += 8)
                {
                    var d = Avx.LoadVector256(xr + c) - vm;
                    acc = Fma.MultiplyAdd(d, d, acc);
                }
                varSum = Vector256.Sum(acc);
            }
#endif
            for (; c < dim; c++)
            {
                float d = xr[c] - mean;
                varSum += d * d;
            }
            float invStd = 1f / MathF.Sqrt(varSum * invDim + eps);
            c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && dim >= 16)
            {
                var vm = Vector512.Create(mean);
                var vi = Vector512.Create(invStd);
                for (; c + 16 <= dim; c += 16)
                {
                    var norm = (Vector512.Load(xr + c) - vm) * vi;
                    Avx512F.FusedMultiplyAdd(norm, Vector512.Load(g + c), Vector512.Load(b + c)).Store(yr + c);
                }
            }
            else if (Path >= MesmPath.Avx2 && dim >= 8)
            {
                var vm = Vector256.Create(mean);
                var vi = Vector256.Create(invStd);
                for (; c + 8 <= dim; c += 8)
                {
                    var norm = (Avx.LoadVector256(xr + c) - vm) * vi;
                    Avx.Store(yr + c, Fma.MultiplyAdd(norm, Avx.LoadVector256(g + c), Avx.LoadVector256(b + c)));
                }
            }
#endif
            for (; c < dim; c++) yr[c] = (xr[c] - mean) * invStd * g[c] + b[c];
        }
    }

    public static void DepthwiseConv1d(float* x, int inFrames, int outStart, int outFrames, int ch, int kernel, int dilation, float* w, float* b, float* y)
    {
        int half = kernel >> 1;
        for (int i = 0; i < outFrames; i++)
        {
            int t = outStart + i;
            float* yt = y + i * ch;
            int c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && ch >= 16)
            {
                for (; c + 16 <= ch; c += 16)
                {
                    var acc = Vector512.Load(b + c);
                    for (int j = 0; j < kernel; j++)
                    {
                        int ti = t + (j - half) * dilation;
                        if ((uint)ti < (uint)inFrames)
                            acc = Avx512F.FusedMultiplyAdd(Vector512.Load(x + ti * ch + c), Vector512.Load(w + j * ch + c), acc);
                    }
                    acc.Store(yt + c);
                }
            }
            if (Path >= MesmPath.Avx2 && ch - c >= 8)
            {
                for (; c + 8 <= ch; c += 8)
                {
                    var acc = Avx.LoadVector256(b + c);
                    for (int j = 0; j < kernel; j++)
                    {
                        int ti = t + (j - half) * dilation;
                        if ((uint)ti < (uint)inFrames)
                            acc = Fma.MultiplyAdd(Avx.LoadVector256(x + ti * ch + c), Avx.LoadVector256(w + j * ch + c), acc);
                    }
                    Avx.Store(yt + c, acc);
                }
            }
#endif
            if (c < ch)
            {
                for (int cc = c; cc < ch; cc++) yt[cc] = b[cc];
                for (int j = 0; j < kernel; j++)
                {
                    int ti = t + (j - half) * dilation;
                    if ((uint)ti >= (uint)inFrames) continue;
                    float* xt = x + ti * ch;
                    float* wj = w + j * ch;
                    for (int cc = c; cc < ch; cc++) yt[cc] += xt[cc] * wj[cc];
                }
            }
        }
    }

    public static void BiEma(float* x, float* y, int frames, int ch, float* af, float* ab, float* sc, float* state)
    {
        int half = ch >> 1;
        Mem.Clear((byte*)state, (nuint)(half * 4));
        for (int t = 0; t < frames; t++)
        {
            float* xt = x + t * ch;
            float* yt = y + t * ch;
            int c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && half >= 16)
            {
                var one = Vector512<float>.One;
                for (; c + 16 <= half; c += 16)
                {
                    var a = Vector512.Load(af + c);
                    var s = Avx512F.FusedMultiplyAdd(a, Vector512.Load(state + c), (one - a) * Vector512.Load(xt + c));
                    s.Store(state + c);
                    Avx512F.FusedMultiplyAdd(Vector512.Load(sc + c), s, Vector512.Load(yt + c)).Store(yt + c);
                }
            }
            if (Path >= MesmPath.Avx2 && half - c >= 8)
            {
                var one = Vector256<float>.One;
                for (; c + 8 <= half; c += 8)
                {
                    var a = Avx.LoadVector256(af + c);
                    var s = Fma.MultiplyAdd(a, Avx.LoadVector256(state + c), (one - a) * Avx.LoadVector256(xt + c));
                    Avx.Store(state + c, s);
                    Avx.Store(yt + c, Fma.MultiplyAdd(Avx.LoadVector256(sc + c), s, Avx.LoadVector256(yt + c)));
                }
            }
#endif
            for (; c < half; c++)
            {
                float a = af[c];
                float s = a * state[c] + (1f - a) * xt[c];
                state[c] = s;
                yt[c] += sc[c] * s;
            }
        }
        Mem.Clear((byte*)state, (nuint)(half * 4));
        for (int t = frames - 1; t >= 0; t--)
        {
            float* xt = x + t * ch + half;
            float* yt = y + t * ch + half;
            int c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && half >= 16)
            {
                var one = Vector512<float>.One;
                for (; c + 16 <= half; c += 16)
                {
                    var a = Vector512.Load(ab + c);
                    var s = Avx512F.FusedMultiplyAdd(a, Vector512.Load(state + c), (one - a) * Vector512.Load(xt + c));
                    s.Store(state + c);
                    Avx512F.FusedMultiplyAdd(Vector512.Load(sc + half + c), s, Vector512.Load(yt + c)).Store(yt + c);
                }
            }
            if (Path >= MesmPath.Avx2 && half - c >= 8)
            {
                var one = Vector256<float>.One;
                for (; c + 8 <= half; c += 8)
                {
                    var a = Avx.LoadVector256(ab + c);
                    var s = Fma.MultiplyAdd(a, Avx.LoadVector256(state + c), (one - a) * Avx.LoadVector256(xt + c));
                    Avx.Store(state + c, s);
                    Avx.Store(yt + c, Fma.MultiplyAdd(Avx.LoadVector256(sc + half + c), s, Avx.LoadVector256(yt + c)));
                }
            }
#endif
            for (; c < half; c++)
            {
                float a = ab[c];
                float s = a * state[c] + (1f - a) * xt[c];
                state[c] = s;
                yt[c] += sc[half + c] * s;
            }
        }
    }

    public static void Forward300(in MesmModel.Fft300Tables tbl, float* input, float* outRe, float* outIm, float* workRe, float* workIm)
    {
        for (int i = 0; i < 150; i++)
        {
            workRe[i] = input[2 * i];
            workIm[i] = input[2 * i + 1];
        }
        Fft150Scalar(tbl, workRe, workIm, false);
        for (int k = 0; k < MesmModel.Bins; k++)
        {
            int a = k == 150 ? 0 : k;
            int b = k == 0 ? 0 : 150 - k;
            float xr = workRe[a], xi = workIm[a];
            float yr = workRe[b], yi = -workIm[b];
            float er = 0.5f * (xr + yr);
            float ei = 0.5f * (xi + yi);
            float or = 0.5f * (xi - yi);
            float oi = -0.5f * (xr - yr);
            float sr = tbl.SplitRe[k], si = tbl.SplitIm[k];
            outRe[k] = er + sr * or - si * oi;
            outIm[k] = ei + sr * oi + si * or;
        }
    }

    public static void Inverse300(in MesmModel.Fft300Tables tbl, float* inRe, float* inIm, float* output, float* workRe, float* workIm)
    {
        for (int k = 0; k < 150; k++)
        {
            float xr = inRe[k];
            float xi = k == 0 ? 0f : inIm[k];
            float yr = inRe[150 - k];
            float yi = k == 0 ? 0f : -inIm[150 - k];
            float er = xr + yr;
            float ei = xi + yi;
            float dr = xr - yr;
            float di = xi - yi;
            float wr = tbl.SplitRe[k];
            float wi = -tbl.SplitIm[k];
            float or = dr * wr - di * wi;
            float oi = dr * wi + di * wr;
            workRe[k] = er - oi;
            workIm[k] = ei + or;
        }
        Fft150Scalar(tbl, workRe, workIm, true);
        const float scale = 1f / 300f;
        for (int i = 0; i < 150; i++)
        {
            output[2 * i] = workRe[i] * scale;
            output[2 * i + 1] = workIm[i] * scale;
        }
    }

    static void Fft150Scalar(in MesmModel.Fft300Tables tbl, float* re, float* im, bool inverse)
    {
        float* sr = stackalloc float[150];
        float* si = stackalloc float[150];
        float sign = inverse ? -1f : 1f;
        const float c5a = 0.30901699437494745f;
        const float c5b = -0.80901699437494745f;
        const float s5a = -0.9510565162951535f;
        const float s5b = -0.5877852522924731f;
        const float s3 = -0.8660254037844386f;

        float ss5a = sign * s5a;
        float ss5b = sign * s5b;
        float ss3 = sign * s3;

        for (int n0 = 0; n0 < 30; n0++)
        {
            float r0 = re[n0], i0 = im[n0];
            float r1 = re[n0 + 30], i1 = im[n0 + 30];
            float r2 = re[n0 + 60], i2 = im[n0 + 60];
            float r3 = re[n0 + 90], i3 = im[n0 + 90];
            float r4 = re[n0 + 120], i4 = im[n0 + 120];
            float t1r = r1 + r4, t1i = i1 + i4;
            float t2r = r2 + r3, t2i = i2 + i3;
            float t3r = r1 - r4, t3i = i1 - i4;
            float t4r = r2 - r3, t4i = i2 - i3;
            sr[n0] = r0 + t1r + t2r;
            si[n0] = i0 + t1i + t2i;
            float a1r = r0 + c5a * t1r + c5b * t2r, a1i = i0 + c5a * t1i + c5b * t2i;
            float a2r = r0 + c5b * t1r + c5a * t2r, a2i = i0 + c5b * t1i + c5a * t2i;
            float b1r = ss5a * t3r + ss5b * t4r, b1i = ss5a * t3i + ss5b * t4i;
            float b2r = ss5b * t3r - ss5a * t4r, b2i = ss5b * t3i - ss5a * t4i;
            sr[n0 + 30] = a1r - b1i; si[n0 + 30] = a1i + b1r;
            sr[n0 + 120] = a1r + b1i; si[n0 + 120] = a1i - b1r;
            sr[n0 + 60] = a2r - b2i; si[n0 + 60] = a2i + b2r;
            sr[n0 + 90] = a2r + b2i; si[n0 + 90] = a2i - b2r;
        }
        for (int n = 0; n < 30; n++)
        {
            for (int k = 1; k < 5; k++)
            {
                int ti = (k - 1) * 30 + n;
                float wr = tbl.Tw150Re[ti], wi = sign * tbl.Tw150Im[ti];
                int idx = k * 30 + n;
                float xr = sr[idx], xi = si[idx];
                sr[idx] = xr * wr - xi * wi;
                si[idx] = xr * wi + xi * wr;
            }
        }
        for (int g = 0; g < 5; g++)
        {
            int gb = g * 30;
            for (int n0 = 0; n0 < 6; n0++)
            {
                float r0 = sr[gb + n0], i0 = si[gb + n0];
                float r1 = sr[gb + n0 + 6], i1 = si[gb + n0 + 6];
                float r2 = sr[gb + n0 + 12], i2 = si[gb + n0 + 12];
                float r3 = sr[gb + n0 + 18], i3 = si[gb + n0 + 18];
                float r4 = sr[gb + n0 + 24], i4 = si[gb + n0 + 24];
                float t1r = r1 + r4, t1i = i1 + i4;
                float t2r = r2 + r3, t2i = i2 + i3;
                float t3r = r1 - r4, t3i = i1 - i4;
                float t4r = r2 - r3, t4i = i2 - i3;
                re[gb + n0] = r0 + t1r + t2r;
                im[gb + n0] = i0 + t1i + t2i;
                float a1r = r0 + c5a * t1r + c5b * t2r, a1i = i0 + c5a * t1i + c5b * t2i;
                float a2r = r0 + c5b * t1r + c5a * t2r, a2i = i0 + c5b * t1i + c5a * t2i;
                float b1r = ss5a * t3r + ss5b * t4r, b1i = ss5a * t3i + ss5b * t4i;
                float b2r = ss5b * t3r - ss5a * t4r, b2i = ss5b * t3i - ss5a * t4i;
                re[gb + n0 + 6] = a1r - b1i; im[gb + n0 + 6] = a1i + b1r;
                re[gb + n0 + 24] = a1r + b1i; im[gb + n0 + 24] = a1i - b1r;
                re[gb + n0 + 12] = a2r - b2i; im[gb + n0 + 12] = a2i + b2r;
                re[gb + n0 + 18] = a2r + b2i; im[gb + n0 + 18] = a2i - b2r;
            }
            for (int n = 0; n < 6; n++)
            {
                for (int k = 1; k < 5; k++)
                {
                    int ti = (k - 1) * 6 + n;
                    float wr = tbl.Tw30Re[ti], wi = sign * tbl.Tw30Im[ti];
                    int idx = gb + k * 6 + n;
                    float xr = re[idx], xi = im[idx];
                    re[idx] = xr * wr - xi * wi;
                    im[idx] = xr * wi + xi * wr;
                }
            }
        }
        for (int g = 0; g < 25; g++)
        {
            int gb = g * 6;
            for (int n0 = 0; n0 < 2; n0++)
            {
                float r0 = re[gb + n0], i0 = im[gb + n0];
                float r1 = re[gb + n0 + 2], i1 = im[gb + n0 + 2];
                float r2 = re[gb + n0 + 4], i2 = im[gb + n0 + 4];
                float tr = r1 + r2, ti = i1 + i2;
                float dr = r1 - r2, di = i1 - i2;
                sr[gb + n0] = r0 + tr;
                si[gb + n0] = i0 + ti;
                float ar = r0 - 0.5f * tr, ai = i0 - 0.5f * ti;
                float br = ss3 * dr, bi = ss3 * di;
                sr[gb + n0 + 2] = ar - bi; si[gb + n0 + 2] = ai + br;
                sr[gb + n0 + 4] = ar + bi; si[gb + n0 + 4] = ai - br;
            }
            float w1r = 0.5f, w1i = sign * s3;
            float w2r = -0.5f, w2i = sign * s3;
            {
                float xr = sr[gb + 3], xi = si[gb + 3];
                sr[gb + 3] = xr * w1r - xi * w1i;
                si[gb + 3] = xr * w1i + xi * w1r;
                xr = sr[gb + 5]; xi = si[gb + 5];
                sr[gb + 5] = xr * w2r - xi * w2i;
                si[gb + 5] = xr * w2i + xi * w2r;
            }
        }
        for (int k0 = 0; k0 < 5; k0++)
        for (int k1 = 0; k1 < 5; k1++)
        for (int k2 = 0; k2 < 3; k2++)
        {
            int gb = ((k0 * 5 + k1) * 3 + k2) * 2;
            float r0 = sr[gb], i0 = si[gb];
            float r1 = sr[gb + 1], i1 = si[gb + 1];
            int o0 = k0 + 5 * (k1 + 5 * k2);
            int o1 = o0 + 75;
            re[o0] = r0 + r1; im[o0] = i0 + i1;
            re[o1] = r0 - r1; im[o1] = i0 - i1;
        }
    }

    public static void Forward300Batch(in MesmModel.Fft300Tables tbl, float* inSoa, int lanes, float* outReSoa, float* outImSoa, float* workReSoa, float* workImSoa, float* scratchReSoa, float* scratchImSoa)
    {
        for (int i = 0; i < 150; i++)
        {
            int dst = i * lanes;
            int s0 = (2 * i) * lanes;
            int s1 = (2 * i + 1) * lanes;
            Buffer.MemoryCopy(inSoa + s0, workReSoa + dst, lanes * 4, lanes * 4);
            Buffer.MemoryCopy(inSoa + s1, workImSoa + dst, lanes * 4, lanes * 4);
        }
        Fft150Batch(tbl, workReSoa, workImSoa, scratchReSoa, scratchImSoa, lanes, false);
        for (int k = 0; k < MesmModel.Bins; k++)
        {
            int a = (k == 150 ? 0 : k) * lanes;
            int b = (k == 0 ? 0 : 150 - k) * lanes;
            int o = k * lanes;
            float sr = tbl.SplitRe[k], si = tbl.SplitIm[k];
            int l = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && lanes == 16)
            {
                var xr = Vector512.Load(workReSoa + a);
                var xi = Vector512.Load(workImSoa + a);
                var yr = Vector512.Load(workReSoa + b);
                var yi = -Vector512.Load(workImSoa + b);
                var half = Vector512.Create(0.5f);
                var er = (xr + yr) * half;
                var ei = (xi + yi) * half;
                var orv = (xi - yi) * half;
                var oiv = (yr - xr) * half;
                var vsr = Vector512.Create(sr);
                var vsi = Vector512.Create(si);
                (er + vsr * orv - vsi * oiv).Store(outReSoa + o);
                (ei + vsr * oiv + vsi * orv).Store(outImSoa + o);
                continue;
            }
            if (Path >= MesmPath.Avx2 && lanes >= 8)
            {
                var vsr = Vector256.Create(sr);
                var vsi = Vector256.Create(si);
                var half = Vector256.Create(0.5f);
                for (; l + 8 <= lanes; l += 8)
                {
                    var xr = Avx.LoadVector256(workReSoa + a + l);
                    var xi = Avx.LoadVector256(workImSoa + a + l);
                    var yr = Avx.LoadVector256(workReSoa + b + l);
                    var yi = -Avx.LoadVector256(workImSoa + b + l);
                    var er = (xr + yr) * half;
                    var ei = (xi + yi) * half;
                    var orv = (xi - yi) * half;
                    var oiv = (yr - xr) * half;
                    Avx.Store(outReSoa + o + l, er + vsr * orv - vsi * oiv);
                    Avx.Store(outImSoa + o + l, ei + vsr * oiv + vsi * orv);
                }
            }
#endif
            for (; l < lanes; l++)
            {
                float xr = workReSoa[a + l], xi = workImSoa[a + l];
                float yr = workReSoa[b + l], yi = -workImSoa[b + l];
                float er = 0.5f * (xr + yr);
                float ei = 0.5f * (xi + yi);
                float orv = 0.5f * (xi - yi);
                float oiv = 0.5f * (yr - xr);
                outReSoa[o + l] = er + sr * orv - si * oiv;
                outImSoa[o + l] = ei + sr * oiv + si * orv;
            }
        }
    }

    public static void Inverse300Batch(in MesmModel.Fft300Tables tbl, float* inReSoa, float* inImSoa, int lanes, float* outSoa, float* workReSoa, float* workImSoa, float* scratchReSoa, float* scratchImSoa)
    {
        for (int k = 0; k < 150; k++)
        {
            int o = k * lanes;
            int mb = (150 - k) * lanes;
            float wr = tbl.SplitRe[k], wi = -tbl.SplitIm[k];
            int l = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && lanes == 16)
            {
                var xr = Vector512.Load(inReSoa + o);
                var xi = k == 0 ? Vector512<float>.Zero : Vector512.Load(inImSoa + o);
                var yr = Vector512.Load(inReSoa + mb);
                var yi = k == 0 ? Vector512<float>.Zero : -Vector512.Load(inImSoa + mb);
                var er = xr + yr;
                var ei = xi + yi;
                var dr = xr - yr;
                var di = xi - yi;
                var vwr = Vector512.Create(wr);
                var vwi = Vector512.Create(wi);
                var orv = dr * vwr - di * vwi;
                var oiv = dr * vwi + di * vwr;
                (er - oiv).Store(workReSoa + o);
                (ei + orv).Store(workImSoa + o);
                continue;
            }
            if (Path >= MesmPath.Avx2 && lanes >= 8)
            {
                var vwr = Vector256.Create(wr);
                var vwi = Vector256.Create(wi);
                for (; l + 8 <= lanes; l += 8)
                {
                    var xr = Avx.LoadVector256(inReSoa + o + l);
                    var xi = k == 0 ? Vector256<float>.Zero : Avx.LoadVector256(inImSoa + o + l);
                    var yr = Avx.LoadVector256(inReSoa + mb + l);
                    var yi = k == 0 ? Vector256<float>.Zero : -Avx.LoadVector256(inImSoa + mb + l);
                    var er = xr + yr;
                    var ei = xi + yi;
                    var dr = xr - yr;
                    var di = xi - yi;
                    var orv = dr * vwr - di * vwi;
                    var oiv = dr * vwi + di * vwr;
                    Avx.Store(workReSoa + o + l, er - oiv);
                    Avx.Store(workImSoa + o + l, ei + orv);
                }
            }
#endif
            for (; l < lanes; l++)
            {
                float xr = inReSoa[o + l];
                float xi = k == 0 ? 0f : inImSoa[o + l];
                float yr = inReSoa[mb + l];
                float yi = k == 0 ? 0f : -inImSoa[mb + l];
                float er = xr + yr;
                float ei = xi + yi;
                float dr = xr - yr;
                float di = xi - yi;
                float orv = dr * wr - di * wi;
                float oiv = dr * wi + di * wr;
                workReSoa[o + l] = er - oiv;
                workImSoa[o + l] = ei + orv;
            }
        }
        Fft150Batch(tbl, workReSoa, workImSoa, scratchReSoa, scratchImSoa, lanes, true);
        const float scale = 1f / 300f;
        for (int i = 0; i < 150; i++)
        {
            int src = i * lanes;
            int d0 = (2 * i) * lanes;
            int d1 = (2 * i + 1) * lanes;
            int l = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && lanes == 16)
            {
                var vs = Vector512.Create(scale);
                (Vector512.Load(workReSoa + src) * vs).Store(outSoa + d0);
                (Vector512.Load(workImSoa + src) * vs).Store(outSoa + d1);
                continue;
            }
            if (Path >= MesmPath.Avx2 && lanes >= 8)
            {
                var vs = Vector256.Create(scale);
                for (; l + 8 <= lanes; l += 8)
                {
                    Avx.Store(outSoa + d0 + l, Avx.LoadVector256(workReSoa + src + l) * vs);
                    Avx.Store(outSoa + d1 + l, Avx.LoadVector256(workImSoa + src + l) * vs);
                }
            }
#endif
            for (; l < lanes; l++)
            {
                outSoa[d0 + l] = workReSoa[src + l] * scale;
                outSoa[d1 + l] = workImSoa[src + l] * scale;
            }
        }
    }

    static void Fft150Batch(in MesmModel.Fft300Tables tbl, float* re, float* im, float* sr, float* si, int lanes, bool inverse)
    {
        float sign = inverse ? -1f : 1f;
        const float c5a = 0.30901699437494745f;
        const float c5b = -0.80901699437494745f;
        float ss5a = sign * -0.9510565162951535f;
        float ss5b = sign * -0.5877852522924731f;
        float ss3 = sign * -0.8660254037844386f;

        for (int n0 = 0; n0 < 30; n0++)
            Radix5Batch(re, im, sr, si, n0, 30, lanes, c5a, c5b, ss5a, ss5b);
        for (int n = 0; n < 30; n++)
        {
            for (int k = 1; k < 5; k++)
            {
                int ti = (k - 1) * 30 + n;
                TwiddleBatch(sr, si, (k * 30 + n) * lanes, lanes, tbl.Tw150Re[ti], sign * tbl.Tw150Im[ti]);
            }
        }
        for (int g = 0; g < 5; g++)
        {
            int gb = g * 30;
            for (int n0 = 0; n0 < 6; n0++)
                Radix5Batch(sr, si, re, im, gb + n0, 6, lanes, c5a, c5b, ss5a, ss5b);
            for (int n = 0; n < 6; n++)
            {
                for (int k = 1; k < 5; k++)
                {
                    int ti = (k - 1) * 6 + n;
                    TwiddleBatch(re, im, (gb + k * 6 + n) * lanes, lanes, tbl.Tw30Re[ti], sign * tbl.Tw30Im[ti]);
                }
            }
        }
        for (int g = 0; g < 25; g++)
        {
            int gb = g * 6;
            for (int n0 = 0; n0 < 2; n0++)
                Radix3Batch(re, im, sr, si, gb + n0, 2, lanes, ss3);
            TwiddleBatch(sr, si, (gb + 3) * lanes, lanes, 0.5f, ss3);
            TwiddleBatch(sr, si, (gb + 5) * lanes, lanes, -0.5f, ss3);
        }
        for (int k0 = 0; k0 < 5; k0++)
        for (int k1 = 0; k1 < 5; k1++)
        for (int k2 = 0; k2 < 3; k2++)
        {
            int gb = ((k0 * 5 + k1) * 3 + k2) * 2 * lanes;
            int g1 = gb + lanes;
            int o0 = (k0 + 5 * (k1 + 5 * k2)) * lanes;
            int o1 = o0 + 75 * lanes;
            for (int l = 0; l < lanes; l++)
            {
                float r0 = sr[gb + l], i0 = si[gb + l];
                float r1 = sr[g1 + l], i1 = si[g1 + l];
                re[o0 + l] = r0 + r1; im[o0 + l] = i0 + i1;
                re[o1 + l] = r0 - r1; im[o1 + l] = i0 - i1;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void TwiddleBatch(float* re, float* im, int off, int lanes, float wr, float wi)
    {
        int l = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && lanes == 16)
        {
            var xr = Vector512.Load(re + off);
            var xi = Vector512.Load(im + off);
            var vwr = Vector512.Create(wr);
            var vwi = Vector512.Create(wi);
            (xr * vwr - xi * vwi).Store(re + off);
            (xr * vwi + xi * vwr).Store(im + off);
            return;
        }
        if (Path >= MesmPath.Avx2 && lanes >= 8)
        {
            var vwr = Vector256.Create(wr);
            var vwi = Vector256.Create(wi);
            for (; l + 8 <= lanes; l += 8)
            {
                var xr = Avx.LoadVector256(re + off + l);
                var xi = Avx.LoadVector256(im + off + l);
                Avx.Store(re + off + l, xr * vwr - xi * vwi);
                Avx.Store(im + off + l, xr * vwi + xi * vwr);
            }
        }
#endif
        for (; l < lanes; l++)
        {
            float xr = re[off + l], xi = im[off + l];
            re[off + l] = xr * wr - xi * wi;
            im[off + l] = xr * wi + xi * wr;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Radix5Batch(float* inRe, float* inIm, float* outRe, float* outIm, int baseIdx, int stride, int lanes, float c5a, float c5b, float s5a, float s5b)
    {
        int p0 = baseIdx * lanes;
        int p1 = (baseIdx + stride) * lanes;
        int p2 = (baseIdx + 2 * stride) * lanes;
        int p3 = (baseIdx + 3 * stride) * lanes;
        int p4 = (baseIdx + 4 * stride) * lanes;
        int l = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && lanes == 16)
        {
            var r0 = Vector512.Load(inRe + p0); var i0 = Vector512.Load(inIm + p0);
            var r1 = Vector512.Load(inRe + p1); var i1 = Vector512.Load(inIm + p1);
            var r2 = Vector512.Load(inRe + p2); var i2 = Vector512.Load(inIm + p2);
            var r3 = Vector512.Load(inRe + p3); var i3 = Vector512.Load(inIm + p3);
            var r4 = Vector512.Load(inRe + p4); var i4 = Vector512.Load(inIm + p4);
            var t1r = r1 + r4; var t1i = i1 + i4;
            var t2r = r2 + r3; var t2i = i2 + i3;
            var t3r = r1 - r4; var t3i = i1 - i4;
            var t4r = r2 - r3; var t4i = i2 - i3;
            var vc5a = Vector512.Create(c5a); var vc5b = Vector512.Create(c5b);
            var vs5a = Vector512.Create(s5a); var vs5b = Vector512.Create(s5b);
            (r0 + t1r + t2r).Store(outRe + p0); (i0 + t1i + t2i).Store(outIm + p0);
            var a1r = r0 + vc5a * t1r + vc5b * t2r; var a1i = i0 + vc5a * t1i + vc5b * t2i;
            var a2r = r0 + vc5b * t1r + vc5a * t2r; var a2i = i0 + vc5b * t1i + vc5a * t2i;
            var b1r = vs5a * t3r + vs5b * t4r; var b1i = vs5a * t3i + vs5b * t4i;
            var b2r = vs5b * t3r - vs5a * t4r; var b2i = vs5b * t3i - vs5a * t4i;
            (a1r - b1i).Store(outRe + p1); (a1i + b1r).Store(outIm + p1);
            (a1r + b1i).Store(outRe + p4); (a1i - b1r).Store(outIm + p4);
            (a2r - b2i).Store(outRe + p2); (a2i + b2r).Store(outIm + p2);
            (a2r + b2i).Store(outRe + p3); (a2i - b2r).Store(outIm + p3);
            return;
        }
        if (Path >= MesmPath.Avx2 && lanes >= 8)
        {
            var vc5a = Vector256.Create(c5a); var vc5b = Vector256.Create(c5b);
            var vs5a = Vector256.Create(s5a); var vs5b = Vector256.Create(s5b);
            for (; l + 8 <= lanes; l += 8)
            {
                var r0 = Avx.LoadVector256(inRe + p0 + l); var i0 = Avx.LoadVector256(inIm + p0 + l);
                var r1 = Avx.LoadVector256(inRe + p1 + l); var i1 = Avx.LoadVector256(inIm + p1 + l);
                var r2 = Avx.LoadVector256(inRe + p2 + l); var i2 = Avx.LoadVector256(inIm + p2 + l);
                var r3 = Avx.LoadVector256(inRe + p3 + l); var i3 = Avx.LoadVector256(inIm + p3 + l);
                var r4 = Avx.LoadVector256(inRe + p4 + l); var i4 = Avx.LoadVector256(inIm + p4 + l);
                var t1r = r1 + r4; var t1i = i1 + i4;
                var t2r = r2 + r3; var t2i = i2 + i3;
                var t3r = r1 - r4; var t3i = i1 - i4;
                var t4r = r2 - r3; var t4i = i2 - i3;
                Avx.Store(outRe + p0 + l, r0 + t1r + t2r); Avx.Store(outIm + p0 + l, i0 + t1i + t2i);
                var a1r = r0 + vc5a * t1r + vc5b * t2r; var a1i = i0 + vc5a * t1i + vc5b * t2i;
                var a2r = r0 + vc5b * t1r + vc5a * t2r; var a2i = i0 + vc5b * t1i + vc5a * t2i;
                var b1r = vs5a * t3r + vs5b * t4r; var b1i = vs5a * t3i + vs5b * t4i;
                var b2r = vs5b * t3r - vs5a * t4r; var b2i = vs5b * t3i - vs5a * t4i;
                Avx.Store(outRe + p1 + l, a1r - b1i); Avx.Store(outIm + p1 + l, a1i + b1r);
                Avx.Store(outRe + p4 + l, a1r + b1i); Avx.Store(outIm + p4 + l, a1i - b1r);
                Avx.Store(outRe + p2 + l, a2r - b2i); Avx.Store(outIm + p2 + l, a2i + b2r);
                Avx.Store(outRe + p3 + l, a2r + b2i); Avx.Store(outIm + p3 + l, a2i - b2r);
            }
        }
#endif
        for (; l < lanes; l++)
        {
            float r0 = inRe[p0 + l], i0 = inIm[p0 + l];
            float r1 = inRe[p1 + l], i1 = inIm[p1 + l];
            float r2 = inRe[p2 + l], i2 = inIm[p2 + l];
            float r3 = inRe[p3 + l], i3 = inIm[p3 + l];
            float r4 = inRe[p4 + l], i4 = inIm[p4 + l];
            float t1r = r1 + r4, t1i = i1 + i4;
            float t2r = r2 + r3, t2i = i2 + i3;
            float t3r = r1 - r4, t3i = i1 - i4;
            float t4r = r2 - r3, t4i = i2 - i3;
            outRe[p0 + l] = r0 + t1r + t2r; outIm[p0 + l] = i0 + t1i + t2i;
            float a1r = r0 + c5a * t1r + c5b * t2r, a1i = i0 + c5a * t1i + c5b * t2i;
            float a2r = r0 + c5b * t1r + c5a * t2r, a2i = i0 + c5b * t1i + c5a * t2i;
            float b1r = s5a * t3r + s5b * t4r, b1i = s5a * t3i + s5b * t4i;
            float b2r = s5b * t3r - s5a * t4r, b2i = s5b * t3i - s5a * t4i;
            outRe[p1 + l] = a1r - b1i; outIm[p1 + l] = a1i + b1r;
            outRe[p4 + l] = a1r + b1i; outIm[p4 + l] = a1i - b1r;
            outRe[p2 + l] = a2r - b2i; outIm[p2 + l] = a2i + b2r;
            outRe[p3 + l] = a2r + b2i; outIm[p3 + l] = a2i - b2r;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Radix3Batch(float* inRe, float* inIm, float* outRe, float* outIm, int baseIdx, int stride, int lanes, float s3)
    {
        int p0 = baseIdx * lanes;
        int p1 = (baseIdx + stride) * lanes;
        int p2 = (baseIdx + 2 * stride) * lanes;
        int l = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && lanes == 16)
        {
            var r0 = Vector512.Load(inRe + p0); var i0 = Vector512.Load(inIm + p0);
            var r1 = Vector512.Load(inRe + p1); var i1 = Vector512.Load(inIm + p1);
            var r2 = Vector512.Load(inRe + p2); var i2 = Vector512.Load(inIm + p2);
            var tr = r1 + r2; var ti = i1 + i2;
            var dr = r1 - r2; var di = i1 - i2;
            var half = Vector512.Create(0.5f);
            var vs3 = Vector512.Create(s3);
            (r0 + tr).Store(outRe + p0); (i0 + ti).Store(outIm + p0);
            var ar = r0 - half * tr; var ai = i0 - half * ti;
            var br = vs3 * dr; var bi = vs3 * di;
            (ar - bi).Store(outRe + p1); (ai + br).Store(outIm + p1);
            (ar + bi).Store(outRe + p2); (ai - br).Store(outIm + p2);
            return;
        }
        if (Path >= MesmPath.Avx2 && lanes >= 8)
        {
            var half = Vector256.Create(0.5f);
            var vs3 = Vector256.Create(s3);
            for (; l + 8 <= lanes; l += 8)
            {
                var r0 = Avx.LoadVector256(inRe + p0 + l); var i0 = Avx.LoadVector256(inIm + p0 + l);
                var r1 = Avx.LoadVector256(inRe + p1 + l); var i1 = Avx.LoadVector256(inIm + p1 + l);
                var r2 = Avx.LoadVector256(inRe + p2 + l); var i2 = Avx.LoadVector256(inIm + p2 + l);
                var tr = r1 + r2; var ti = i1 + i2;
                var dr = r1 - r2; var di = i1 - i2;
                Avx.Store(outRe + p0 + l, r0 + tr); Avx.Store(outIm + p0 + l, i0 + ti);
                var ar = r0 - half * tr; var ai = i0 - half * ti;
                var br = vs3 * dr; var bi = vs3 * di;
                Avx.Store(outRe + p1 + l, ar - bi); Avx.Store(outIm + p1 + l, ai + br);
                Avx.Store(outRe + p2 + l, ar + bi); Avx.Store(outIm + p2 + l, ai - br);
            }
        }
#endif
        for (; l < lanes; l++)
        {
            float r0 = inRe[p0 + l], i0 = inIm[p0 + l];
            float r1 = inRe[p1 + l], i1 = inIm[p1 + l];
            float r2 = inRe[p2 + l], i2 = inIm[p2 + l];
            float tr = r1 + r2, ti = i1 + i2;
            float dr = r1 - r2, di = i1 - i2;
            outRe[p0 + l] = r0 + tr; outIm[p0 + l] = i0 + ti;
            float ar = r0 - 0.5f * tr, ai = i0 - 0.5f * ti;
            float br = s3 * dr, bi = s3 * di;
            outRe[p1 + l] = ar - bi; outIm[p1 + l] = ai + br;
            outRe[p2 + l] = ar + bi; outIm[p2 + l] = ai - br;
        }
    }

    public static void HarmonicExcite150(float* dst, float phiStart, float dphi, int harmonics, float t0)
    {
        const float Pi = 3.1415926535897932f;
        if (harmonics <= 0)
        {
            Mem.Clear((byte*)dst, 150 * 4);
            return;
        }
        if (dphi == 0f)
        {
            float ang = (phiStart - MathF.Round(phiStart)) * Pi;
            VectorMath.SinCos(ang, out float s1, out _);
            float val;
            if (Math.Abs(s1) < 1e-6f) val = 0.1f * harmonics;
            else
            {
                VectorMath.SinCos(harmonics * ang, out float sh, out _);
                VectorMath.SinCos((harmonics + 1) * ang, out float sh1, out _);
                val = 0.1f * sh * sh1 / s1;
            }
            for (int n = 0; n < 150; n++) dst[n] = val;
            return;
        }
        float h = harmonics;
        float h1 = harmonics + 1;
        float ang0 = (phiStart + dphi * t0) * Pi;
        float dAng = dphi * (Pi / 300f);
        int i = 0;
#if NEEDLE_SIMD
        if (Path >= MesmPath.Avx2)
        {
            var ramp = Vector256.Create(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f);
            var vdAng = Vector256.Create(dAng);
            var vang0 = Vector256.Create(ang0);
            var vh = Vector256.Create(h);
            var vh1 = Vector256.Create(h1);
            var veps = Vector256.Create(1e-6f);
            var vpt1 = Vector256.Create(0.1f);
            var vabsMask = Vector256.Create(0x7FFFFFFF).AsSingle();
            for (; i + 8 <= 150; i += 8)
            {
                var ang = Fma.MultiplyAdd(ramp + Vector256.Create((float)i), vdAng, vang0);
                VectorMath.SinCos(ang, out var sn, out _);
                VectorMath.SinCos(ang * vh, out var sh, out _);
                VectorMath.SinCos(ang * vh1, out var sh1, out _);
                var small = Avx.CompareLessThan(sn & vabsMask, veps);
                var ratio = sh * sh1 / Avx.BlendVariable(sn, Vector256<float>.One, small);
                var val = vpt1 * Avx.BlendVariable(ratio, vh, small);
                Avx.Store(dst + i, val);
            }
        }
#endif
        for (; i < 150; i++)
        {
            float ang = ang0 + i * dAng;
            VectorMath.SinCos(ang, out float sn, out _);
            if (Math.Abs(sn) < 1e-6f) dst[i] = 0.1f * h;
            else
            {
                VectorMath.SinCos(h * ang, out float sH, out _);
                VectorMath.SinCos(h1 * ang, out float sH1, out _);
                dst[i] = 0.1f * sH * sH1 / sn;
            }
        }
    }

    public static void FilterSpectrumBatch16(
        in MesmModel.Fft300Tables tbl,
        float* ch0,
        float* delaySteps16,
        float* fftReSoa, float* fftImSoa,
        float* znReSoa, float* znImSoa,
        bool useZnExt,
        float* noiseDc16, float* noiseAcRe16, float* noiseAcIm16)
    {
        float* logH = stackalloc float[16];
        float* hr = stackalloc float[16];
        float* hi = stackalloc float[16];
        float* logN = stackalloc float[16];
        float* cosD = stackalloc float[16];
        float* sinD = stackalloc float[16];
        float* stepC = stackalloc float[16];
        float* stepS = stackalloc float[16];
        for (int l = 0; l < 16; l++)
        {
            cosD[l] = 1f;
            sinD[l] = 0f;
            VectorMath.SinCos(delaySteps16[l], out stepS[l], out stepC[l]);
        }
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw)
        {
            var vCosD = Vector512.Load(cosD);
            var vSinD = Vector512.Load(sinD);
            var vStepC = Vector512.Load(stepC);
            var vStepS = Vector512.Load(stepS);
            var vSix = Vector512.Create(6f);
            var vEps = Vector512.Create(1e-4f);
            for (int k = 0; k < MesmModel.Bins; k++)
            {
                if (k == 64 || k == 128)
                {
                    for (int l = 0; l < 16; l++) VectorMath.SinCos(delaySteps16[l] * k, out sinD[l], out cosD[l]);
                    vCosD = Vector512.Load(cosD);
                    vSinD = Vector512.Load(sinD);
                }
                int idx = tbl.MelIdx[k];
                float frac = tbl.MelFrac[k];
                float oneMinus = 1f - frac;
                for (int l = 0; l < 16; l++)
                {
                    float* ch = ch0 + l * MesmModel.OutChannels;
                    logH[l] = ch[idx] * oneMinus + ch[idx + 1] * frac;
                    hr[l] = ch[80 + idx] * oneMinus + ch[80 + idx + 1] * frac;
                    hi[l] = ch[160 + idx] * oneMinus + ch[160 + idx + 1] * frac;
                    logN[l] = ch[240 + idx] * oneMinus + ch[240 + idx + 1] * frac;
                }
                var vMagH = VectorMath.Exp(Avx512F.Min(Vector512.Load(logH), vSix));
                var vHr = Vector512.Load(hr);
                var vHi = Vector512.Load(hi);
                var vMagN = VectorMath.Exp(Avx512F.Min(Vector512.Load(logN), vSix));
                var vScaleH = vMagH / Avx512F.Max(Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(vHi, vHi, vHr * vHr)), vEps);
                var vFr = (vHr * vCosD - vHi * vSinD) * vScaleH;
                var vFi = (vHr * vSinD + vHi * vCosD) * vScaleH;
                int off = k * 16;
                var vXr = Vector512.Load(fftReSoa + off);
                var vXi = Vector512.Load(fftImSoa + off);
                var vYr = vXr * vFr - vXi * vFi;
                var vYi = vXr * vFi + vXi * vFr;
                if (useZnExt)
                {
                    vYr = Avx512F.FusedMultiplyAdd(vMagN, Vector512.Load(znReSoa + off), vYr);
                    vYi = Avx512F.FusedMultiplyAdd(vMagN, Vector512.Load(znImSoa + off), vYi);
                }
                else if (k == 0 || k == 150)
                {
                    vYr = Avx512F.FusedMultiplyAdd(vMagN, Vector512.Load(noiseDc16 + (k == 0 ? 0 : 16)), vYr);
                    vYi = Vector512<float>.Zero;
                }
                else
                {
                    int nOff = (k - 1) * 16;
                    vYr = Avx512F.FusedMultiplyAdd(vMagN, Vector512.Load(noiseAcRe16 + nOff), vYr);
                    vYi = Avx512F.FusedMultiplyAdd(vMagN, Vector512.Load(noiseAcIm16 + nOff), vYi);
                }
                vYr.Store(fftReSoa + off);
                vYi.Store(fftImSoa + off);
                var nc = vCosD * vStepC - vSinD * vStepS;
                vSinD = vSinD * vStepC + vCosD * vStepS;
                vCosD = nc;
            }
            return;
        }
#endif
        for (int k = 0; k < MesmModel.Bins; k++)
        {
            if (k == 64 || k == 128)
                for (int l = 0; l < 16; l++) VectorMath.SinCos(delaySteps16[l] * k, out sinD[l], out cosD[l]);
            int idx = tbl.MelIdx[k];
            float frac = tbl.MelFrac[k];
            float oneMinus = 1f - frac;
            int off = k * 16;
            for (int l = 0; l < 16; l++)
            {
                float* ch = ch0 + l * MesmModel.OutChannels;
                float lh = ch[idx] * oneMinus + ch[idx + 1] * frac;
                float hrv = ch[80 + idx] * oneMinus + ch[80 + idx + 1] * frac;
                float hiv = ch[160 + idx] * oneMinus + ch[160 + idx + 1] * frac;
                float ln = ch[240 + idx] * oneMinus + ch[240 + idx + 1] * frac;
                float magH = VectorMath.Exp(lh > 6f ? 6f : lh);
                float norm = MathF.Sqrt(hrv * hrv + hiv * hiv);
                float scaleH = magH / (norm > 1e-4f ? norm : 1e-4f);
                float magN = VectorMath.Exp(ln > 6f ? 6f : ln);
                float c = cosD[l], s = sinD[l];
                float fr = (hrv * c - hiv * s) * scaleH;
                float fi = (hrv * s + hiv * c) * scaleH;
                float xr = fftReSoa[off + l], xi = fftImSoa[off + l];
                float yr = xr * fr - xi * fi;
                float yi = xr * fi + xi * fr;
                if (useZnExt)
                {
                    yr += magN * znReSoa[off + l];
                    yi += magN * znImSoa[off + l];
                }
                else if (k == 0 || k == 150)
                {
                    yr += magN * noiseDc16[(k == 0 ? 0 : 16) + l];
                    yi = 0f;
                }
                else
                {
                    int nOff = (k - 1) * 16 + l;
                    yr += magN * noiseAcRe16[nOff];
                    yi += magN * noiseAcIm16[nOff];
                }
                fftReSoa[off + l] = yr;
                fftImSoa[off + l] = yi;
                float nc = c * stepC[l] - s * stepS[l];
                sinD[l] = s * stepC[l] + c * stepS[l];
                cosD[l] = nc;
            }
        }
    }

    public static void Scale(float* x, int n, float scale)
    {
        int i = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && n >= 16)
        {
            var vs = Vector512.Create(scale);
            for (; i + 16 <= n; i += 16)
                (Vector512.Load(x + i) * vs).Store(x + i);
        }
        if (Path >= MesmPath.Avx2 && n - i >= 8)
        {
            var vs = Vector256.Create(scale);
            for (; i + 8 <= n; i += 8)
                Avx.Store(x + i, Avx.LoadVector256(x + i) * vs);
        }
#endif
        for (; i < n; i++) x[i] *= scale;
    }

    public static void AddScaledPair(float* y0, float* y1, float* sc, int n, float scale)
    {
        int i = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && n >= 16)
        {
            var vs = Vector512.Create(scale);
            for (; i + 16 <= n; i += 16)
            {
                var sv = Vector512.Load(sc + i);
                ((Vector512.Load(y0 + i) + sv) * vs).Store(y0 + i);
                ((Vector512.Load(y1 + i) + sv) * vs).Store(y1 + i);
            }
        }
        if (Path >= MesmPath.Avx2 && n - i >= 8)
        {
            var vs = Vector256.Create(scale);
            for (; i + 8 <= n; i += 8)
            {
                var sv = Avx.LoadVector256(sc + i);
                Avx.Store(y0 + i, (Avx.LoadVector256(y0 + i) + sv) * vs);
                Avx.Store(y1 + i, (Avx.LoadVector256(y1 + i) + sv) * vs);
            }
        }
#endif
        for (; i < n; i++)
        {
            float s = sc[i];
            y0[i] = (y0[i] + s) * scale;
            y1[i] = (y1[i] + s) * scale;
        }
    }

    public static void AffineLeakyRelu02(float* x, float* dst, int rows, int ch, float* a, float* b)
    {
        for (int t = 0; t < rows; t++)
        {
            float* xr = x + t * ch;
            float* nr = dst + t * ch;
            int c = 0;
#if NEEDLE_SIMD
            if (Path == MesmPath.Avx512Bw && ch >= 16)
            {
                var vp = Vector512.Create(0.2f);
                for (; c + 16 <= ch; c += 16)
                {
                    var v = Avx512F.FusedMultiplyAdd(Vector512.Load(xr + c), Vector512.Load(a + c), Vector512.Load(b + c));
                    Avx512F.Max(v, v * vp).Store(nr + c);
                }
            }
            if (Path >= MesmPath.Avx2 && ch - c >= 8)
            {
                var vp = Vector256.Create(0.2f);
                for (; c + 8 <= ch; c += 8)
                {
                    var v = Fma.MultiplyAdd(Avx.LoadVector256(xr + c), Avx.LoadVector256(a + c), Avx.LoadVector256(b + c));
                    Avx.Store(nr + c, Avx.Max(v, v * vp));
                }
            }
#endif
            for (; c < ch; c++)
            {
                float v = xr[c] * a[c] + b[c];
                nr[c] = v >= 0f ? v : 0.2f * v;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Axpy(float* dst, float* src, float w, int n)
    {
        int i = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && n >= 16)
        {
            var vw = Vector512.Create(w);
            for (; i + 16 <= n; i += 16)
                Avx512F.FusedMultiplyAdd(Vector512.Load(src + i), vw, Vector512.Load(dst + i)).Store(dst + i);
        }
        if (Path >= MesmPath.Avx2 && n - i >= 8)
        {
            var vw = Vector256.Create(w);
            for (; i + 8 <= n; i += 8)
                Avx.Store(dst + i, Fma.MultiplyAdd(Avx.LoadVector256(src + i), vw, Avx.LoadVector256(dst + i)));
        }
        if (Path >= MesmPath.Avx2 && n - i >= 4)
        {
            var vw = Vector128.Create(w);
            for (; i + 4 <= n; i += 4)
                Sse.Store(dst + i, Sse.Add(Sse.Multiply(Sse.LoadVector128(src + i), vw), Sse.LoadVector128(dst + i)));
        }
#endif
        for (; i < n; i++) dst[i] += w * src[i];
    }

    public static float SoftmaxInPlace(float* x, int n, float maxVal)
    {
        float sum = 0f;
        int i = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && n >= 16)
        {
            var vm = Vector512.Create(maxVal);
            var acc = Vector512<float>.Zero;
            for (; i + 16 <= n; i += 16)
            {
                var e = VectorMath.Exp(Vector512.Load(x + i) - vm);
                e.Store(x + i);
                acc += e;
            }
            sum = Vector512.Sum(acc);
        }
        if (Path >= MesmPath.Avx2 && n - i >= 8)
        {
            var vm = Vector256.Create(maxVal);
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                var e = VectorMath.Exp(Avx.LoadVector256(x + i) - vm);
                Avx.Store(x + i, e);
                acc += e;
            }
            sum += Vector256.Sum(acc);
        }
#endif
        for (; i < n; i++)
        {
            float e = VectorMath.Exp(x[i] - maxVal);
            x[i] = e;
            sum += e;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(float* a, float* b, int n)
    {
        float sum = 0f;
        int i = 0;
#if NEEDLE_SIMD
        if (Path == MesmPath.Avx512Bw && n >= 16)
        {
            var acc = Vector512<float>.Zero;
            for (; i + 16 <= n; i += 16)
                acc = Avx512F.FusedMultiplyAdd(Vector512.Load(a + i), Vector512.Load(b + i), acc);
            sum = Vector512.Sum(acc);
        }
        if (Path >= MesmPath.Avx2 && n - i >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
                acc = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc);
            sum += Vector256.Sum(acc);
        }
        if (Path >= MesmPath.Avx2 && n - i >= 4)
        {
            var acc = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4)
                acc = Sse.Add(acc, Sse.Multiply(Sse.LoadVector128(a + i), Sse.LoadVector128(b + i)));
            sum += Vector128.Sum(acc);
        }
#endif
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }
}

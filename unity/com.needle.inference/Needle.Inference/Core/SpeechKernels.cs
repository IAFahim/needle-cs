#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
#define NEEDLE_SIMD
#endif
using System;
using System.Runtime.CompilerServices;
#if NEEDLE_SIMD
using System.Diagnostics.CodeAnalysis;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif

namespace Needle;

internal enum SpeechPath : byte
{
    Scalar,
    Vector128,
    Vector256,
    Vector512,
}

internal static unsafe class SpeechKernels
{
    public const int Panel = 16;
    const int Rows = 6;

#if NEEDLE_SIMD
    public static readonly SpeechPath Path = Tiers.Active switch
    {
        CpuTier.Scalar => SpeechPath.Scalar,
        _ when Environment.GetEnvironmentVariable("NEEDLE_SPEECH_V128") != null && Vector128.IsHardwareAccelerated => SpeechPath.Vector128,
        CpuTier.Neon or CpuTier.NeonDot => Vector128.IsHardwareAccelerated ? SpeechPath.Vector128 : SpeechPath.Scalar,
        _ when Tiers.Detected.Avx512 && Avx512F.IsSupported && Vector512.IsHardwareAccelerated && Environment.GetEnvironmentVariable("NEEDLE_NOEVEX") == null => SpeechPath.Vector512,
        _ => Avx2.IsSupported && Fma.IsSupported ? SpeechPath.Vector256 : SpeechPath.Scalar,
    };

    public static bool Wide => Path >= SpeechPath.Vector256;

#else
    public static readonly SpeechPath Path = SpeechPath.Scalar;
#endif

    public static int PackedLength(int k, int n) => (n + Panel - 1) / Panel * Panel * k;

    public static void Pack(ReadOnlySpan<float> weights, int k, int n, float* packed)
    {
        var panels = (n + Panel - 1) / Panel;
        for (var p = 0; p < panels; p++)
        {
            var dst = packed + (nint)p * k * Panel;
            for (var kk = 0; kk < k; kk++)
            for (var j = 0; j < Panel; j++)
            {
                var col = p * Panel + j;
                dst[kk * Panel + j] = col < n ? weights[kk * n + col] : 0f;
            }
        }
    }

    public static void Gemm(float* x, int lda, int m, int k, float* packed, float* bias, float* y, int ldy, int n, bool accumulate) =>
        Gemm(x, lda, m, k, packed, k * Panel, bias, y, ldy, n, accumulate);

    public static void Gemm(float* x, int lda, int m, int k, float* packed, int panelStride, float* bias, float* y, int ldy, int n, bool accumulate)
    {
        var panels = (n + Panel - 1) / Panel;
        float* tail = stackalloc float[Rows * 2 * Panel];
        var p = 0;
#if NEEDLE_SIMD
        if (Path == SpeechPath.Vector512)
        {
            for (; p + 2 <= panels && (p + 2) * Panel <= n; p += 2)
            {
                var w = packed + (nint)p * panelStride;
                var col = p * Panel;
                var b = bias == null ? null : bias + col;
                var r = 0;
                for (; r + Rows <= m; r += Rows) Block6x32(x + (nint)r * lda, lda, k, w, w + panelStride, b, y + (nint)r * ldy + col, ldy, accumulate, Rows);
                if (r < m) Block6x32(x + (nint)r * lda, lda, k, w, w + panelStride, b, y + (nint)r * ldy + col, ldy, accumulate, m - r);
            }
        }
#endif
        for (; p < panels; p++)
        {
            var w = packed + (nint)p * panelStride;
            var col = p * Panel;
            var width = Math.Min(Panel, n - col);
            var b = bias == null ? null : bias + col;
            var r = 0;
            for (; r < m; r += Rows)
            {
                var rows = Math.Min(Rows, m - r);
                if (width == Panel) Block(x + (nint)r * lda, lda, k, w, b, y + (nint)r * ldy + col, ldy, accumulate, rows);
                else
                {
                    Block(x + (nint)r * lda, lda, k, w, null, tail, Panel, false, rows);
                    Finish(tail, rows, width, b, y + (nint)r * ldy + col, ldy, accumulate);
                }
            }
        }
    }

    static void Finish(float* tail, int rows, int width, float* bias, float* y, int ldy, bool accumulate)
    {
        for (var r = 0; r < rows; r++)
        for (var j = 0; j < width; j++)
        {
            var v = tail[r * Panel + j] + (bias == null ? 0f : bias[j]);
            if (accumulate) y[r * ldy + j] += v;
            else y[r * ldy + j] = v;
        }
    }

    static void Block(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate, int rows)
    {
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            if (rows == Rows) Block6V256(x, lda, k, w, bias, y, ldy, accumulate);
            else if (rows >= 3)
            {
                Block3V256(x, lda, k, w, bias, y, ldy, accumulate);
                if (rows > 3) Block(x + 3 * lda, lda, k, w, bias, y + 3 * ldy, ldy, accumulate, rows - 3);
            }
            else
            {
                Block1(x, k, w, bias, y, accumulate);
                if (rows == 2) Block1(x + lda, k, w, bias, y + ldy, accumulate);
            }
            return;
        }
        if (Path == SpeechPath.Vector128)
        {
            if (AdvSimd.Arm64.IsSupported)
            {
                var r = 0;
                for (; r + 4 <= rows; r += 4) Block4Neon(x + (nint)r * lda, lda, k, w, bias, y + (nint)r * ldy, ldy, accumulate);
                if (r + 2 <= rows)
                {
                    Block2Neon(x + (nint)r * lda, lda, k, w, bias, y + (nint)r * ldy, ldy, accumulate);
                    r += 2;
                }
                if (r < rows) Block1(x + (nint)r * lda, k, w, bias, y + (nint)r * ldy, accumulate);
            }
            else if (rows == Rows) Block6V128(x, lda, k, w, bias, y, ldy, accumulate);
            else for (var r = 0; r < rows; r++) Block1(x + (nint)r * lda, k, w, bias, y + (nint)r * ldy, accumulate);
            return;
        }
#endif
        for (var r = 0; r < rows; r++) Block1Scalar(x + (nint)r * lda, k, w, bias, y + (nint)r * ldy, accumulate);
    }

    static void Block1(float* x, int k, float* w, float* bias, float* y, bool accumulate)
    {
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            var a0 = Vector256<float>.Zero;
            var a1 = Vector256<float>.Zero;
            var b0 = Vector256<float>.Zero;
            var b1 = Vector256<float>.Zero;
            var kk = 0;
            for (; kk + 2 <= k; kk += 2)
            {
                var xv = Vector256.Create(x[kk]);
                a0 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel), a0);
                a1 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel + 8), a1);
                xv = Vector256.Create(x[kk + 1]);
                b0 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel + Panel), b0);
                b1 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel + Panel + 8), b1);
            }
            for (; kk < k; kk++)
            {
                var xv = Vector256.Create(x[kk]);
                a0 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel), a0);
                a1 = Fma.MultiplyAdd(xv, Avx.LoadVector256(w + kk * Panel + 8), a1);
            }
            Store256(y, a0 + b0, a1 + b1, bias, accumulate);
            return;
        }
        if (Path == SpeechPath.Vector128)
        {
            var a0 = Vector128<float>.Zero;
            var a1 = Vector128<float>.Zero;
            var a2 = Vector128<float>.Zero;
            var a3 = Vector128<float>.Zero;
            for (var kk = 0; kk < k; kk++)
            {
                var xv = Vector128.Create(x[kk]);
                var row = w + kk * Panel;
                a0 = Fmadd(xv, Vector128.Load(row), a0);
                a1 = Fmadd(xv, Vector128.Load(row + 4), a1);
                a2 = Fmadd(xv, Vector128.Load(row + 8), a2);
                a3 = Fmadd(xv, Vector128.Load(row + 12), a3);
            }
            Store128(y, a0, a1, a2, a3, bias, accumulate);
            return;
        }
#endif
        Block1Scalar(x, k, w, bias, y, accumulate);
    }

    static void Block1Scalar(float* x, int k, float* w, float* bias, float* y, bool accumulate)
    {
        float* acc = stackalloc float[Panel];
        for (var j = 0; j < Panel; j++) acc[j] = 0f;
        for (var kk = 0; kk < k; kk++)
        {
            var xv = x[kk];
            var row = w + kk * Panel;
            for (var j = 0; j < Panel; j++) acc[j] += xv * row[j];
        }
        for (var j = 0; j < Panel; j++)
        {
            var v = acc[j] + (bias == null ? 0f : bias[j]);
            if (accumulate) y[j] += v;
            else y[j] = v;
        }
    }

#if NEEDLE_SIMD
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Fmadd(Vector128<float> a, Vector128<float> b, Vector128<float> c)
    {
        if (AdvSimd.IsSupported) return AdvSimd.FusedMultiplyAdd(c, a, b);
        if (Fma.IsSupported) return Fma.MultiplyAdd(a, b, c);
        return a * b + c;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store256(float* y, Vector256<float> a0, Vector256<float> a1, float* bias, bool accumulate)
    {
        if (bias != null)
        {
            a0 += Avx.LoadVector256(bias);
            a1 += Avx.LoadVector256(bias + 8);
        }
        if (accumulate)
        {
            a0 += Avx.LoadVector256(y);
            a1 += Avx.LoadVector256(y + 8);
        }
        Avx.Store(y, a0);
        Avx.Store(y + 8, a1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store128(float* y, Vector128<float> a0, Vector128<float> a1, Vector128<float> a2, Vector128<float> a3, float* bias, bool accumulate)
    {
        if (bias != null)
        {
            a0 += Vector128.Load(bias);
            a1 += Vector128.Load(bias + 4);
            a2 += Vector128.Load(bias + 8);
            a3 += Vector128.Load(bias + 12);
        }
        if (accumulate)
        {
            a0 += Vector128.Load(y);
            a1 += Vector128.Load(y + 4);
            a2 += Vector128.Load(y + 8);
            a3 += Vector128.Load(y + 12);
        }
        a0.Store(y);
        a1.Store(y + 4);
        a2.Store(y + 8);
        a3.Store(y + 12);
    }

    static void Block6V256(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate)
    {
        Vector256<float> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default;
        Vector256<float> c30 = default, c31 = default, c40 = default, c41 = default, c50 = default, c51 = default;
        float* x0 = x, x1 = x + lda, x2 = x + 2 * lda, x3 = x + 3 * lda, x4 = x + 4 * lda, x5 = x + 5 * lda;
        for (var kk = 0; kk < k; kk++)
        {
            var w0 = Avx.LoadVector256(w);
            var w1 = Avx.LoadVector256(w + 8);
            w += Panel;
            var b = Vector256.Create(x0[kk]);
            c00 = Fma.MultiplyAdd(b, w0, c00);
            c01 = Fma.MultiplyAdd(b, w1, c01);
            b = Vector256.Create(x1[kk]);
            c10 = Fma.MultiplyAdd(b, w0, c10);
            c11 = Fma.MultiplyAdd(b, w1, c11);
            b = Vector256.Create(x2[kk]);
            c20 = Fma.MultiplyAdd(b, w0, c20);
            c21 = Fma.MultiplyAdd(b, w1, c21);
            b = Vector256.Create(x3[kk]);
            c30 = Fma.MultiplyAdd(b, w0, c30);
            c31 = Fma.MultiplyAdd(b, w1, c31);
            b = Vector256.Create(x4[kk]);
            c40 = Fma.MultiplyAdd(b, w0, c40);
            c41 = Fma.MultiplyAdd(b, w1, c41);
            b = Vector256.Create(x5[kk]);
            c50 = Fma.MultiplyAdd(b, w0, c50);
            c51 = Fma.MultiplyAdd(b, w1, c51);
        }
        Store256(y, c00, c01, bias, accumulate);
        Store256(y + ldy, c10, c11, bias, accumulate);
        Store256(y + 2 * ldy, c20, c21, bias, accumulate);
        Store256(y + 3 * ldy, c30, c31, bias, accumulate);
        Store256(y + 4 * ldy, c40, c41, bias, accumulate);
        Store256(y + 5 * ldy, c50, c51, bias, accumulate);
    }

    static void Block3V256(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate)
    {
        Vector256<float> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default;
        float* x0 = x, x1 = x + lda, x2 = x + 2 * lda;
        for (var kk = 0; kk < k; kk++)
        {
            var w0 = Avx.LoadVector256(w);
            var w1 = Avx.LoadVector256(w + 8);
            w += Panel;
            var b = Vector256.Create(x0[kk]);
            c00 = Fma.MultiplyAdd(b, w0, c00);
            c01 = Fma.MultiplyAdd(b, w1, c01);
            b = Vector256.Create(x1[kk]);
            c10 = Fma.MultiplyAdd(b, w0, c10);
            c11 = Fma.MultiplyAdd(b, w1, c11);
            b = Vector256.Create(x2[kk]);
            c20 = Fma.MultiplyAdd(b, w0, c20);
            c21 = Fma.MultiplyAdd(b, w1, c21);
        }
        Store256(y, c00, c01, bias, accumulate);
        Store256(y + ldy, c10, c11, bias, accumulate);
        Store256(y + 2 * ldy, c20, c21, bias, accumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Store512(float* y, Vector512<float> a0, Vector512<float> a1, float* bias, bool accumulate)
    {
        if (bias != null)
        {
            a0 += Vector512.Load(bias);
            a1 += Vector512.Load(bias + 16);
        }
        if (accumulate)
        {
            a0 += Vector512.Load(y);
            a1 += Vector512.Load(y + 16);
        }
        a0.Store(y);
        a1.Store(y + 16);
    }

    static void Block6x32(float* x, int lda, int k, float* wa, float* wb, float* bias, float* y, int ldy, bool accumulate, int rows)
    {
        Vector512<float> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default;
        Vector512<float> c30 = default, c31 = default, c40 = default, c41 = default, c50 = default, c51 = default;
        float* x0 = x, x1 = rows > 1 ? x + lda : x, x2 = rows > 2 ? x + 2 * lda : x, x3 = rows > 3 ? x + 3 * lda : x, x4 = rows > 4 ? x + 4 * lda : x, x5 = rows > 5 ? x + 5 * lda : x;
        for (var kk = 0; kk < k; kk++)
        {
            var w0 = Vector512.Load(wa);
            var w1 = Vector512.Load(wb);
            wa += Panel;
            wb += Panel;
            var b = Vector512.Create(x0[kk]);
            c00 = Avx512F.FusedMultiplyAdd(b, w0, c00);
            c01 = Avx512F.FusedMultiplyAdd(b, w1, c01);
            b = Vector512.Create(x1[kk]);
            c10 = Avx512F.FusedMultiplyAdd(b, w0, c10);
            c11 = Avx512F.FusedMultiplyAdd(b, w1, c11);
            b = Vector512.Create(x2[kk]);
            c20 = Avx512F.FusedMultiplyAdd(b, w0, c20);
            c21 = Avx512F.FusedMultiplyAdd(b, w1, c21);
            b = Vector512.Create(x3[kk]);
            c30 = Avx512F.FusedMultiplyAdd(b, w0, c30);
            c31 = Avx512F.FusedMultiplyAdd(b, w1, c31);
            b = Vector512.Create(x4[kk]);
            c40 = Avx512F.FusedMultiplyAdd(b, w0, c40);
            c41 = Avx512F.FusedMultiplyAdd(b, w1, c41);
            b = Vector512.Create(x5[kk]);
            c50 = Avx512F.FusedMultiplyAdd(b, w0, c50);
            c51 = Avx512F.FusedMultiplyAdd(b, w1, c51);
        }
        Store512(y, c00, c01, bias, accumulate);
        if (rows > 1) Store512(y + ldy, c10, c11, bias, accumulate);
        if (rows > 2) Store512(y + 2 * ldy, c20, c21, bias, accumulate);
        if (rows > 3) Store512(y + 3 * ldy, c30, c31, bias, accumulate);
        if (rows > 4) Store512(y + 4 * ldy, c40, c41, bias, accumulate);
        if (rows > 5) Store512(y + 5 * ldy, c50, c51, bias, accumulate);
    }

    static void Block6V128(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate)
    {
        for (var half = 0; half < 2; half++)
        {
            var rows = x + (nint)half * 3 * lda;
            Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector128<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector128<float> d0 = default, d1 = default, d2 = default, d3 = default;
            float* r0 = rows, r1 = rows + lda, r2 = rows + 2 * lda;
            var wp = w;
            for (var kk = 0; kk < k; kk++)
            {
                var w0 = Vector128.Load(wp);
                var w1 = Vector128.Load(wp + 4);
                var w2 = Vector128.Load(wp + 8);
                var w3 = Vector128.Load(wp + 12);
                wp += Panel;
                var s = Vector128.Create(r0[kk]);
                a0 = Fmadd(s, w0, a0);
                a1 = Fmadd(s, w1, a1);
                a2 = Fmadd(s, w2, a2);
                a3 = Fmadd(s, w3, a3);
                s = Vector128.Create(r1[kk]);
                b0 = Fmadd(s, w0, b0);
                b1 = Fmadd(s, w1, b1);
                b2 = Fmadd(s, w2, b2);
                b3 = Fmadd(s, w3, b3);
                s = Vector128.Create(r2[kk]);
                d0 = Fmadd(s, w0, d0);
                d1 = Fmadd(s, w1, d1);
                d2 = Fmadd(s, w2, d2);
                d3 = Fmadd(s, w3, d3);
            }
            var yy = y + (nint)half * 3 * ldy;
            Store128(yy, a0, a1, a2, a3, bias, accumulate);
            Store128(yy + ldy, b0, b1, b2, b3, bias, accumulate);
            Store128(yy + 2 * ldy, d0, d1, d2, d3, bias, accumulate);
        }
    }

    static void Block4Neon(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate)
    {
        Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector128<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector128<float> c0 = default, c1 = default, c2 = default, c3 = default;
        Vector128<float> d0 = default, d1 = default, d2 = default, d3 = default;
        float* r0 = x, r1 = x + lda, r2 = x + 2 * lda, r3 = x + 3 * lda;
        var wp = w;
        var kk = 0;
        for (; kk + 4 <= k; kk += 4)
        {
            var x0 = AdvSimd.LoadVector128(r0 + kk);
            var x1 = AdvSimd.LoadVector128(r1 + kk);
            var x2 = AdvSimd.LoadVector128(r2 + kk);
            var x3 = AdvSimd.LoadVector128(r3 + kk);
            Step4(wp, x0, x1, x2, x3, 0, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3, ref c0, ref c1, ref c2, ref c3, ref d0, ref d1, ref d2, ref d3);
            Step4(wp + Panel, x0, x1, x2, x3, 1, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3, ref c0, ref c1, ref c2, ref c3, ref d0, ref d1, ref d2, ref d3);
            Step4(wp + 2 * Panel, x0, x1, x2, x3, 2, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3, ref c0, ref c1, ref c2, ref c3, ref d0, ref d1, ref d2, ref d3);
            Step4(wp + 3 * Panel, x0, x1, x2, x3, 3, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3, ref c0, ref c1, ref c2, ref c3, ref d0, ref d1, ref d2, ref d3);
            wp += 4 * Panel;
        }
        for (; kk < k; kk++)
        {
            var x0 = Vector128.CreateScalarUnsafe(r0[kk]);
            var x1 = Vector128.CreateScalarUnsafe(r1[kk]);
            var x2 = Vector128.CreateScalarUnsafe(r2[kk]);
            var x3 = Vector128.CreateScalarUnsafe(r3[kk]);
            Step4(wp, x0, x1, x2, x3, 0, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3, ref c0, ref c1, ref c2, ref c3, ref d0, ref d1, ref d2, ref d3);
            wp += Panel;
        }
        Store128(y, a0, a1, a2, a3, bias, accumulate);
        Store128(y + ldy, b0, b1, b2, b3, bias, accumulate);
        Store128(y + 2 * ldy, c0, c1, c2, c3, bias, accumulate);
        Store128(y + 3 * ldy, d0, d1, d2, d3, bias, accumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Step4(float* wp, Vector128<float> x0, Vector128<float> x1, Vector128<float> x2, Vector128<float> x3, [ConstantExpected(Max = 3)] byte lane,
        ref Vector128<float> a0, ref Vector128<float> a1, ref Vector128<float> a2, ref Vector128<float> a3,
        ref Vector128<float> b0, ref Vector128<float> b1, ref Vector128<float> b2, ref Vector128<float> b3,
        ref Vector128<float> c0, ref Vector128<float> c1, ref Vector128<float> c2, ref Vector128<float> c3,
        ref Vector128<float> d0, ref Vector128<float> d1, ref Vector128<float> d2, ref Vector128<float> d3)
    {
        var w0 = AdvSimd.LoadVector128(wp);
        var w1 = AdvSimd.LoadVector128(wp + 4);
        var w2 = AdvSimd.LoadVector128(wp + 8);
        var w3 = AdvSimd.LoadVector128(wp + 12);
        a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, w0, x0, lane);
        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, w1, x0, lane);
        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, w2, x0, lane);
        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, w3, x0, lane);
        b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, w0, x1, lane);
        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, w1, x1, lane);
        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, w2, x1, lane);
        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, w3, x1, lane);
        c0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(c0, w0, x2, lane);
        c1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(c1, w1, x2, lane);
        c2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(c2, w2, x2, lane);
        c3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(c3, w3, x2, lane);
        d0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(d0, w0, x3, lane);
        d1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(d1, w1, x3, lane);
        d2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(d2, w2, x3, lane);
        d3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(d3, w3, x3, lane);
    }

    static void Block2Neon(float* x, int lda, int k, float* w, float* bias, float* y, int ldy, bool accumulate)
    {
        Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector128<float> b0 = default, b1 = default, b2 = default, b3 = default;
        float* r0 = x, r1 = x + lda;
        var wp = w;
        var kk = 0;
        for (; kk + 4 <= k; kk += 4)
        {
            var x0 = AdvSimd.LoadVector128(r0 + kk);
            var x1 = AdvSimd.LoadVector128(r1 + kk);
            Step2(wp, x0, x1, 0, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            Step2(wp + Panel, x0, x1, 1, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            Step2(wp + 2 * Panel, x0, x1, 2, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            Step2(wp + 3 * Panel, x0, x1, 3, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            wp += 4 * Panel;
        }
        for (; kk < k; kk++)
        {
            Step2(wp, Vector128.CreateScalarUnsafe(r0[kk]), Vector128.CreateScalarUnsafe(r1[kk]), 0, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            wp += Panel;
        }
        Store128(y, a0, a1, a2, a3, bias, accumulate);
        Store128(y + ldy, b0, b1, b2, b3, bias, accumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Step2(float* wp, Vector128<float> x0, Vector128<float> x1, [ConstantExpected(Max = 3)] byte lane,
        ref Vector128<float> a0, ref Vector128<float> a1, ref Vector128<float> a2, ref Vector128<float> a3,
        ref Vector128<float> b0, ref Vector128<float> b1, ref Vector128<float> b2, ref Vector128<float> b3)
    {
        var w0 = AdvSimd.LoadVector128(wp);
        var w1 = AdvSimd.LoadVector128(wp + 4);
        var w2 = AdvSimd.LoadVector128(wp + 8);
        var w3 = AdvSimd.LoadVector128(wp + 12);
        a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, w0, x0, lane);
        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, w1, x0, lane);
        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, w2, x0, lane);
        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, w3, x0, lane);
        b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, w0, x1, lane);
        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, w1, x1, lane);
        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, w2, x1, lane);
        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, w3, x1, lane);
    }
#endif

    public static void ScoresT(float** q, float* kt, int ldk, int hd, int from, int to, float** scores, int offset)
    {
        var j = from;
        float* s0 = scores[0] + offset, s1 = scores[1] + offset, s2 = scores[2] + offset, s3 = scores[3] + offset;
        float* q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
#if NEEDLE_SIMD
        if (Path == SpeechPath.Vector512)
        {
            for (; j + 32 <= to; j += 32)
            {
                Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
                Vector512<float> b0 = default, b1 = default, b2 = default, b3 = default;
                var col = kt + j;
                for (var d = 0; d < hd; d++)
                {
                    var kv = Vector512.Load(col + d * ldk);
                    var kw = Vector512.Load(col + d * ldk + 16);
                    var x0 = Vector512.Create(q0[d]);
                    var x1 = Vector512.Create(q1[d]);
                    var x2 = Vector512.Create(q2[d]);
                    var x3 = Vector512.Create(q3[d]);
                    a0 = Avx512F.FusedMultiplyAdd(x0, kv, a0);
                    a1 = Avx512F.FusedMultiplyAdd(x1, kv, a1);
                    a2 = Avx512F.FusedMultiplyAdd(x2, kv, a2);
                    a3 = Avx512F.FusedMultiplyAdd(x3, kv, a3);
                    b0 = Avx512F.FusedMultiplyAdd(x0, kw, b0);
                    b1 = Avx512F.FusedMultiplyAdd(x1, kw, b1);
                    b2 = Avx512F.FusedMultiplyAdd(x2, kw, b2);
                    b3 = Avx512F.FusedMultiplyAdd(x3, kw, b3);
                }
                a0.Store(s0 + j);
                a1.Store(s1 + j);
                a2.Store(s2 + j);
                a3.Store(s3 + j);
                b0.Store(s0 + j + 16);
                b1.Store(s1 + j + 16);
                b2.Store(s2 + j + 16);
                b3.Store(s3 + j + 16);
            }
        }
        if (Path >= SpeechPath.Vector256)
        {
            for (; j + 16 <= to; j += 16)
            {
                Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
                Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
                var col = kt + j;
                for (var d = 0; d < hd; d++)
                {
                    var kv = Avx.LoadVector256(col + d * ldk);
                    var kw = Avx.LoadVector256(col + d * ldk + 8);
                    var x0 = Vector256.Create(q0[d]);
                    var x1 = Vector256.Create(q1[d]);
                    var x2 = Vector256.Create(q2[d]);
                    var x3 = Vector256.Create(q3[d]);
                    a0 = Fma.MultiplyAdd(x0, kv, a0);
                    a1 = Fma.MultiplyAdd(x1, kv, a1);
                    a2 = Fma.MultiplyAdd(x2, kv, a2);
                    a3 = Fma.MultiplyAdd(x3, kv, a3);
                    b0 = Fma.MultiplyAdd(x0, kw, b0);
                    b1 = Fma.MultiplyAdd(x1, kw, b1);
                    b2 = Fma.MultiplyAdd(x2, kw, b2);
                    b3 = Fma.MultiplyAdd(x3, kw, b3);
                }
                Avx.Store(s0 + j, a0);
                Avx.Store(s1 + j, a1);
                Avx.Store(s2 + j, a2);
                Avx.Store(s3 + j, a3);
                Avx.Store(s0 + j + 8, b0);
                Avx.Store(s1 + j + 8, b1);
                Avx.Store(s2 + j + 8, b2);
                Avx.Store(s3 + j + 8, b3);
            }
            for (; j + 8 <= to; j += 8)
            {
                Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
                var col = kt + j;
                for (var d = 0; d < hd; d++)
                {
                    var kv = Avx.LoadVector256(col + d * ldk);
                    a0 = Fma.MultiplyAdd(Vector256.Create(q0[d]), kv, a0);
                    a1 = Fma.MultiplyAdd(Vector256.Create(q1[d]), kv, a1);
                    a2 = Fma.MultiplyAdd(Vector256.Create(q2[d]), kv, a2);
                    a3 = Fma.MultiplyAdd(Vector256.Create(q3[d]), kv, a3);
                }
                Avx.Store(s0 + j, a0);
                Avx.Store(s1 + j, a1);
                Avx.Store(s2 + j, a2);
                Avx.Store(s3 + j, a3);
            }
        }
        else if (Path == SpeechPath.Vector128)
        {
            if (AdvSimd.Arm64.IsSupported && (hd & 3) == 0)
                for (; j + 8 <= to; j += 8)
                    Scores8Neon(q0, q1, q2, q3, kt + j, ldk, hd, s0 + j, s1 + j, s2 + j, s3 + j);
            for (; j + 4 <= to; j += 4)
            {
                Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
                var col = kt + j;
                for (var d = 0; d < hd; d++)
                {
                    var kv = Vector128.Load(col + d * ldk);
                    a0 = Fmadd(Vector128.Create(q0[d]), kv, a0);
                    a1 = Fmadd(Vector128.Create(q1[d]), kv, a1);
                    a2 = Fmadd(Vector128.Create(q2[d]), kv, a2);
                    a3 = Fmadd(Vector128.Create(q3[d]), kv, a3);
                }
                a0.Store(s0 + j);
                a1.Store(s1 + j);
                a2.Store(s2 + j);
                a3.Store(s3 + j);
            }
        }
#endif
        for (; j < to; j++)
        {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (var d = 0; d < hd; d++)
            {
                var kv = kt[d * ldk + j];
                a0 += q0[d] * kv;
                a1 += q1[d] * kv;
                a2 += q2[d] * kv;
                a3 += q3[d] * kv;
            }
            s0[j] = a0;
            s1[j] = a1;
            s2[j] = a2;
            s3[j] = a3;
        }
    }

#if NEEDLE_SIMD
    static void Scores8Neon(float* q0, float* q1, float* q2, float* q3, float* col, int ldk, int hd, float* s0, float* s1, float* s2, float* s3)
    {
        Vector128<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector128<float> b0 = default, b1 = default, b2 = default, b3 = default;
        for (var d = 0; d < hd; d += 4)
        {
            var x0 = AdvSimd.LoadVector128(q0 + d);
            var x1 = AdvSimd.LoadVector128(q1 + d);
            var x2 = AdvSimd.LoadVector128(q2 + d);
            var x3 = AdvSimd.LoadVector128(q3 + d);
            var p = col + (nint)d * ldk;
            ScoreStep(p, x0, x1, x2, x3, 0, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            ScoreStep(p + ldk, x0, x1, x2, x3, 1, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            ScoreStep(p + 2 * ldk, x0, x1, x2, x3, 2, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
            ScoreStep(p + 3 * ldk, x0, x1, x2, x3, 3, ref a0, ref a1, ref a2, ref a3, ref b0, ref b1, ref b2, ref b3);
        }
        a0.Store(s0);
        b0.Store(s0 + 4);
        a1.Store(s1);
        b1.Store(s1 + 4);
        a2.Store(s2);
        b2.Store(s2 + 4);
        a3.Store(s3);
        b3.Store(s3 + 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ScoreStep(float* p, Vector128<float> x0, Vector128<float> x1, Vector128<float> x2, Vector128<float> x3, [ConstantExpected(Max = 3)] byte lane,
        ref Vector128<float> a0, ref Vector128<float> a1, ref Vector128<float> a2, ref Vector128<float> a3,
        ref Vector128<float> b0, ref Vector128<float> b1, ref Vector128<float> b2, ref Vector128<float> b3)
    {
        var k0 = AdvSimd.LoadVector128(p);
        var k1 = AdvSimd.LoadVector128(p + 4);
        a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, k0, x0, lane);
        b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, k1, x0, lane);
        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, k0, x1, lane);
        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, k1, x1, lane);
        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, k0, x2, lane);
        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, k1, x2, lane);
        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, k0, x3, lane);
        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, k1, x3, lane);
    }
#endif

    public static float ScaleMax(float* s, int n, float scale)
    {
        var max = float.NegativeInfinity;
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && n >= 8)
        {
            var sv = Vector256.Create(scale);
            var mv = Vector256.Create(float.NegativeInfinity);
            for (; i + 8 <= n; i += 8)
            {
                var v = Avx.LoadVector256(s + i) * sv;
                Avx.Store(s + i, v);
                mv = Avx.Max(mv, v);
            }
            var l = Vector256.Max(mv, Avx.Permute2x128(mv, mv, 1)).GetLower();
            l = Vector128.Max(l, Sse.Shuffle(l, l, 0b_01_00_11_10));
            l = Vector128.Max(l, Sse.Shuffle(l, l, 0b_10_11_00_01));
            max = l.ToScalar();
        }
        else if (Path == SpeechPath.Vector128 && n >= 4)
        {
            var sv = Vector128.Create(scale);
            var mv = Vector128.Create(float.NegativeInfinity);
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(s + i) * sv;
                v.Store(s + i);
                mv = Vector128.Max(mv, v);
            }
            max = Math.Max(Math.Max(mv.GetElement(0), mv.GetElement(1)), Math.Max(mv.GetElement(2), mv.GetElement(3)));
        }
#endif
        for (; i < n; i++)
        {
            var v = s[i] * scale;
            s[i] = v;
            if (v > max) max = v;
        }
        return max;
    }

    public static float ExpShiftSum(float* s, int n, float shift)
    {
        var i = 0;
        var sum = 0f;
#if NEEDLE_SIMD
        if (Path == SpeechPath.Vector512 && n >= 16)
        {
            var sh = Vector512.Create(shift);
            var acc = Vector512<float>.Zero;
            for (; i + 16 <= n; i += 16)
            {
                var e = VectorMath.Exp(Vector512.Load(s + i) - sh);
                e.Store(s + i);
                acc += e;
            }
            sum = Vector512.Sum(acc);
        }
        if (Path >= SpeechPath.Vector256)
        {
            var sh = Vector256.Create(shift);
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                var e = VectorMath.Exp(Avx.LoadVector256(s + i) - sh);
                Avx.Store(s + i, e);
                acc += e;
            }
            sum += Vector256.Sum(acc);
        }
        else if (Path == SpeechPath.Vector128)
        {
            var sh = Vector128.Create(shift);
            var acc = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4)
            {
                var e = VectorMath.Exp(Vector128.Load(s + i) - sh);
                e.Store(s + i);
                acc += e;
            }
            sum = Vector128.Sum(acc);
        }
#endif
        for (; i < n; i++)
        {
            var e = VectorMath.Exp(s[i] - shift);
            s[i] = e;
            sum += e;
        }
        return sum;
    }

    public static void WeightedRows(float* weights, float scale, float* rows, int count, int stride, float* o, int hd = -1)
    {
        if (hd < 0) hd = stride;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && (hd == 40 || hd == 24))
        {
            var a0 = Avx.LoadVector256(o);
            var a1 = Avx.LoadVector256(o + 8);
            var a2 = Avx.LoadVector256(o + 16);
            if (hd == 40)
            {
                var a3 = Avx.LoadVector256(o + 24);
                var a4 = Avx.LoadVector256(o + 32);
                for (var j = 0; j < count; j++)
                {
                    var w = Vector256.Create(weights[j] * scale);
                    var r = rows + j * stride;
                    a0 = Fma.MultiplyAdd(w, Avx.LoadVector256(r), a0);
                    a1 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 8), a1);
                    a2 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 16), a2);
                    a3 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 24), a3);
                    a4 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 32), a4);
                }
                Avx.Store(o + 24, a3);
                Avx.Store(o + 32, a4);
            }
            else
            {
                var b0 = Vector256<float>.Zero;
                var b1 = Vector256<float>.Zero;
                var b2 = Vector256<float>.Zero;
                var j = 0;
                for (; j + 2 <= count; j += 2)
                {
                    var w = Vector256.Create(weights[j] * scale);
                    var v = Vector256.Create(weights[j + 1] * scale);
                    var r = rows + j * stride;
                    var t = r + stride;
                    a0 = Fma.MultiplyAdd(w, Avx.LoadVector256(r), a0);
                    a1 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 8), a1);
                    a2 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 16), a2);
                    b0 = Fma.MultiplyAdd(v, Avx.LoadVector256(t), b0);
                    b1 = Fma.MultiplyAdd(v, Avx.LoadVector256(t + 8), b1);
                    b2 = Fma.MultiplyAdd(v, Avx.LoadVector256(t + 16), b2);
                }
                for (; j < count; j++)
                {
                    var w = Vector256.Create(weights[j] * scale);
                    var r = rows + j * stride;
                    a0 = Fma.MultiplyAdd(w, Avx.LoadVector256(r), a0);
                    a1 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 8), a1);
                    a2 = Fma.MultiplyAdd(w, Avx.LoadVector256(r + 16), a2);
                }
                a0 += b0;
                a1 += b1;
                a2 += b2;
            }
            Avx.Store(o, a0);
            Avx.Store(o + 8, a1);
            Avx.Store(o + 16, a2);
            return;
        }
#endif
        for (var j = 0; j < count; j++) Axpy(weights[j] * scale, rows + j * stride, o, hd);
    }

    public static void Scale(float* x, float alpha, int n)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            var av = Vector256.Create(alpha);
            for (; i + 8 <= n; i += 8) Avx.Store(x + i, Avx.LoadVector256(x + i) * av);
        }
        else if (Path == SpeechPath.Vector128)
        {
            var av = Vector128.Create(alpha);
            for (; i + 4 <= n; i += 4) (Vector128.Load(x + i) * av).Store(x + i);
        }
#endif
        for (; i < n; i++) x[i] *= alpha;
    }

    public static void WeightedRows2(float* w0, float* w1, float* rows, int count, int stride, float* o0, float* o1, int hd)
    {
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && hd == 40 && o1 != null)
        {
            var a0 = Avx.LoadVector256(o0);
            var a1 = Avx.LoadVector256(o0 + 8);
            var a2 = Avx.LoadVector256(o0 + 16);
            var a3 = Avx.LoadVector256(o0 + 24);
            var a4 = Avx.LoadVector256(o0 + 32);
            var b0 = Avx.LoadVector256(o1);
            var b1 = Avx.LoadVector256(o1 + 8);
            var b2 = Avx.LoadVector256(o1 + 16);
            var b3 = Avx.LoadVector256(o1 + 24);
            var b4 = Avx.LoadVector256(o1 + 32);
            for (var j = 0; j < count; j++)
            {
                var r = rows + j * stride;
                var x = Vector256.Create(w0[j]);
                var y = Vector256.Create(w1[j]);
                var v0 = Avx.LoadVector256(r);
                var v1 = Avx.LoadVector256(r + 8);
                var v2 = Avx.LoadVector256(r + 16);
                var v3 = Avx.LoadVector256(r + 24);
                var v4 = Avx.LoadVector256(r + 32);
                a0 = Fma.MultiplyAdd(x, v0, a0);
                a1 = Fma.MultiplyAdd(x, v1, a1);
                a2 = Fma.MultiplyAdd(x, v2, a2);
                a3 = Fma.MultiplyAdd(x, v3, a3);
                a4 = Fma.MultiplyAdd(x, v4, a4);
                b0 = Fma.MultiplyAdd(y, v0, b0);
                b1 = Fma.MultiplyAdd(y, v1, b1);
                b2 = Fma.MultiplyAdd(y, v2, b2);
                b3 = Fma.MultiplyAdd(y, v3, b3);
                b4 = Fma.MultiplyAdd(y, v4, b4);
            }
            Avx.Store(o0, a0);
            Avx.Store(o0 + 8, a1);
            Avx.Store(o0 + 16, a2);
            Avx.Store(o0 + 24, a3);
            Avx.Store(o0 + 32, a4);
            Avx.Store(o1, b0);
            Avx.Store(o1 + 8, b1);
            Avx.Store(o1 + 16, b2);
            Avx.Store(o1 + 24, b3);
            Avx.Store(o1 + 32, b4);
            return;
        }
        if (Path >= SpeechPath.Vector128 && (hd & 3) == 0)
        {
            var dummy = stackalloc float[hd];
            var p1 = o1 != null ? o1 : dummy;
            var ww = w1 != null ? w1 : w0;
            if (hd == 40 && AdvSimd.Arm64.IsSupported)
            {
                Weighted40Neon(w0, ww, rows, count, stride, o0, p1);
                return;
            }
            for (var d0 = 0; d0 < hd; d0 += 16)
            {
                var vecs = Math.Min(16, hd - d0) >> 2;
                Vector128<float> a0 = Vector128.Load(o0 + d0), b0 = Vector128.Load(p1 + d0);
                Vector128<float> a1 = vecs > 1 ? Vector128.Load(o0 + d0 + 4) : default, b1 = vecs > 1 ? Vector128.Load(p1 + d0 + 4) : default;
                Vector128<float> a2 = vecs > 2 ? Vector128.Load(o0 + d0 + 8) : default, b2 = vecs > 2 ? Vector128.Load(p1 + d0 + 8) : default;
                Vector128<float> a3 = vecs > 3 ? Vector128.Load(o0 + d0 + 12) : default, b3 = vecs > 3 ? Vector128.Load(p1 + d0 + 12) : default;
                var r = rows + d0;
                if (vecs == 4)
                {
                    for (var j = 0; j < count; j++, r += stride)
                    {
                        var x = Vector128.Create(w0[j]);
                        var y = Vector128.Create(ww[j]);
                        var v0 = Vector128.Load(r);
                        var v1 = Vector128.Load(r + 4);
                        var v2 = Vector128.Load(r + 8);
                        var v3 = Vector128.Load(r + 12);
                        a0 = Fmadd(x, v0, a0);
                        a1 = Fmadd(x, v1, a1);
                        a2 = Fmadd(x, v2, a2);
                        a3 = Fmadd(x, v3, a3);
                        b0 = Fmadd(y, v0, b0);
                        b1 = Fmadd(y, v1, b1);
                        b2 = Fmadd(y, v2, b2);
                        b3 = Fmadd(y, v3, b3);
                    }
                }
                else
                {
                    for (var j = 0; j < count; j++, r += stride)
                    {
                        var x = Vector128.Create(w0[j]);
                        var y = Vector128.Create(ww[j]);
                        var v0 = Vector128.Load(r);
                        a0 = Fmadd(x, v0, a0);
                        b0 = Fmadd(y, v0, b0);
                        if (vecs > 1)
                        {
                            var v1 = Vector128.Load(r + 4);
                            a1 = Fmadd(x, v1, a1);
                            b1 = Fmadd(y, v1, b1);
                        }
                        if (vecs > 2)
                        {
                            var v2 = Vector128.Load(r + 8);
                            a2 = Fmadd(x, v2, a2);
                            b2 = Fmadd(y, v2, b2);
                        }
                    }
                }
                a0.Store(o0 + d0);
                b0.Store(p1 + d0);
                if (vecs > 1) { a1.Store(o0 + d0 + 4); b1.Store(p1 + d0 + 4); }
                if (vecs > 2) { a2.Store(o0 + d0 + 8); b2.Store(p1 + d0 + 8); }
                if (vecs > 3) { a3.Store(o0 + d0 + 12); b3.Store(p1 + d0 + 12); }
            }
            return;
        }
#endif
        WeightedRows(w0, 1f, rows, count, stride, o0, hd);
        if (o1 != null) WeightedRows(w1, 1f, rows, count, stride, o1, hd);
    }

#if NEEDLE_SIMD
    static void Weighted40Neon(float* w0, float* w1, float* rows, int count, int stride, float* o0, float* o1)
    {
        var a0 = AdvSimd.LoadVector128(o0); var a1 = AdvSimd.LoadVector128(o0 + 4); var a2 = AdvSimd.LoadVector128(o0 + 8);
        var a3 = AdvSimd.LoadVector128(o0 + 12); var a4 = AdvSimd.LoadVector128(o0 + 16); var a5 = AdvSimd.LoadVector128(o0 + 20);
        var a6 = AdvSimd.LoadVector128(o0 + 24); var a7 = AdvSimd.LoadVector128(o0 + 28); var a8 = AdvSimd.LoadVector128(o0 + 32);
        var a9 = AdvSimd.LoadVector128(o0 + 36);
        var b0 = AdvSimd.LoadVector128(o1); var b1 = AdvSimd.LoadVector128(o1 + 4); var b2 = AdvSimd.LoadVector128(o1 + 8);
        var b3 = AdvSimd.LoadVector128(o1 + 12); var b4 = AdvSimd.LoadVector128(o1 + 16); var b5 = AdvSimd.LoadVector128(o1 + 20);
        var b6 = AdvSimd.LoadVector128(o1 + 24); var b7 = AdvSimd.LoadVector128(o1 + 28); var b8 = AdvSimd.LoadVector128(o1 + 32);
        var b9 = AdvSimd.LoadVector128(o1 + 36);
        var r = rows;
        var j = 0;
        for (; j + 4 <= count; j += 4)
        {
            var x = AdvSimd.LoadVector128(w0 + j);
            var y = AdvSimd.LoadVector128(w1 + j);
            Weighted40Step(r, x, y, 0, ref a0, ref a1, ref a2, ref a3, ref a4, ref a5, ref a6, ref a7, ref a8, ref a9, ref b0, ref b1, ref b2, ref b3, ref b4, ref b5, ref b6, ref b7, ref b8, ref b9);
            Weighted40Step(r + stride, x, y, 1, ref a0, ref a1, ref a2, ref a3, ref a4, ref a5, ref a6, ref a7, ref a8, ref a9, ref b0, ref b1, ref b2, ref b3, ref b4, ref b5, ref b6, ref b7, ref b8, ref b9);
            Weighted40Step(r + 2 * stride, x, y, 2, ref a0, ref a1, ref a2, ref a3, ref a4, ref a5, ref a6, ref a7, ref a8, ref a9, ref b0, ref b1, ref b2, ref b3, ref b4, ref b5, ref b6, ref b7, ref b8, ref b9);
            Weighted40Step(r + 3 * stride, x, y, 3, ref a0, ref a1, ref a2, ref a3, ref a4, ref a5, ref a6, ref a7, ref a8, ref a9, ref b0, ref b1, ref b2, ref b3, ref b4, ref b5, ref b6, ref b7, ref b8, ref b9);
            r += 4 * stride;
        }
        for (; j < count; j++, r += stride)
            Weighted40Step(r, Vector128.CreateScalarUnsafe(w0[j]), Vector128.CreateScalarUnsafe(w1[j]), 0, ref a0, ref a1, ref a2, ref a3, ref a4, ref a5, ref a6, ref a7, ref a8, ref a9, ref b0, ref b1, ref b2, ref b3, ref b4, ref b5, ref b6, ref b7, ref b8, ref b9);
        a0.Store(o0); a1.Store(o0 + 4); a2.Store(o0 + 8); a3.Store(o0 + 12); a4.Store(o0 + 16);
        a5.Store(o0 + 20); a6.Store(o0 + 24); a7.Store(o0 + 28); a8.Store(o0 + 32); a9.Store(o0 + 36);
        b0.Store(o1); b1.Store(o1 + 4); b2.Store(o1 + 8); b3.Store(o1 + 12); b4.Store(o1 + 16);
        b5.Store(o1 + 20); b6.Store(o1 + 24); b7.Store(o1 + 28); b8.Store(o1 + 32); b9.Store(o1 + 36);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Weighted40Step(float* r, Vector128<float> x, Vector128<float> y, [ConstantExpected(Max = 3)] byte lane,
        ref Vector128<float> a0, ref Vector128<float> a1, ref Vector128<float> a2, ref Vector128<float> a3, ref Vector128<float> a4,
        ref Vector128<float> a5, ref Vector128<float> a6, ref Vector128<float> a7, ref Vector128<float> a8, ref Vector128<float> a9,
        ref Vector128<float> b0, ref Vector128<float> b1, ref Vector128<float> b2, ref Vector128<float> b3, ref Vector128<float> b4,
        ref Vector128<float> b5, ref Vector128<float> b6, ref Vector128<float> b7, ref Vector128<float> b8, ref Vector128<float> b9)
    {
        var v = AdvSimd.LoadVector128(r);
        a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, v, x, lane); b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, v, y, lane);
        v = AdvSimd.LoadVector128(r + 4);
        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, v, x, lane); b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, v, y, lane);
        v = AdvSimd.LoadVector128(r + 8);
        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, v, x, lane); b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, v, y, lane);
        v = AdvSimd.LoadVector128(r + 12);
        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, v, x, lane); b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, v, y, lane);
        v = AdvSimd.LoadVector128(r + 16);
        a4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a4, v, x, lane); b4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b4, v, y, lane);
        v = AdvSimd.LoadVector128(r + 20);
        a5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a5, v, x, lane); b5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b5, v, y, lane);
        v = AdvSimd.LoadVector128(r + 24);
        a6 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a6, v, x, lane); b6 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b6, v, y, lane);
        v = AdvSimd.LoadVector128(r + 28);
        a7 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a7, v, x, lane); b7 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b7, v, y, lane);
        v = AdvSimd.LoadVector128(r + 32);
        a8 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a8, v, x, lane); b8 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b8, v, y, lane);
        v = AdvSimd.LoadVector128(r + 36);
        a9 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a9, v, x, lane); b9 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b9, v, y, lane);
    }
#endif

    public static float Dot(float* a, float* b, int n)
    {
        var i = 0;
        var sum = 0f;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && n >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8) acc = Fma.MultiplyAdd(Avx.LoadVector256(a + i), Avx.LoadVector256(b + i), acc);
            sum = Vector256.Sum(acc);
        }
        else if (Path == SpeechPath.Vector128 && n >= 4)
        {
            var acc = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4) acc = Fmadd(Vector128.Load(a + i), Vector128.Load(b + i), acc);
            sum = Vector128.Sum(acc);
        }
#endif
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    public static void Axpy(float alpha, float* x, float* y, int n)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            var av = Vector256.Create(alpha);
            for (; i + 8 <= n; i += 8) Avx.Store(y + i, Fma.MultiplyAdd(av, Avx.LoadVector256(x + i), Avx.LoadVector256(y + i)));
        }
        else if (Path == SpeechPath.Vector128)
        {
            var av = Vector128.Create(alpha);
            for (; i + 4 <= n; i += 4) Fmadd(av, Vector128.Load(x + i), Vector128.Load(y + i)).Store(y + i);
        }
#endif
        for (; i < n; i++) y[i] += alpha * x[i];
    }

    public static void LayerNorm(float* x, float* w, float* b, float* y, int n)
    {
        var mean = Sum(x, n) / n;
        var var_ = 0f;
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && n >= 8)
        {
            var mv = Vector256.Create(mean);
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                var d = Avx.LoadVector256(x + i) - mv;
                acc = Fma.MultiplyAdd(d, d, acc);
            }
            var_ = Vector256.Sum(acc);
        }
        else if (Path == SpeechPath.Vector128 && n >= 4)
        {
            var mv = Vector128.Create(mean);
            var acc = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4)
            {
                var d = Vector128.Load(x + i) - mv;
                acc = Fmadd(d, d, acc);
            }
            var_ = Vector128.Sum(acc);
        }
#endif
        for (; i < n; i++)
        {
            var d = x[i] - mean;
            var_ += d * d;
        }
        var inv = 1f / MathF.Sqrt(var_ / n + 1e-5f);
        i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            var mv = Vector256.Create(mean);
            var iv = Vector256.Create(inv);
            for (; i + 8 <= n; i += 8)
                Avx.Store(y + i, Fma.MultiplyAdd((Avx.LoadVector256(x + i) - mv) * iv, Avx.LoadVector256(w + i), Avx.LoadVector256(b + i)));
        }
        else if (Path == SpeechPath.Vector128)
        {
            var mv = Vector128.Create(mean);
            var iv = Vector128.Create(inv);
            for (; i + 4 <= n; i += 4)
                Fmadd((Vector128.Load(x + i) - mv) * iv, Vector128.Load(w + i), Vector128.Load(b + i)).Store(y + i);
        }
#endif
        for (; i < n; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }

    public static float Sum(float* x, int n)
    {
        var i = 0;
        var s = 0f;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256 && n >= 8)
        {
            var acc = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8) acc += Avx.LoadVector256(x + i);
            s = Vector256.Sum(acc);
        }
        else if (Path == SpeechPath.Vector128 && n >= 4)
        {
            var acc = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4) acc += Vector128.Load(x + i);
            s = Vector128.Sum(acc);
        }
#endif
        for (; i < n; i++) s += x[i];
        return s;
    }

    public static void Add(float* x, float* y, float* z, int n)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
            for (; i + 8 <= n; i += 8) Avx.Store(z + i, Avx.LoadVector256(x + i) + Avx.LoadVector256(y + i));
        else if (Path == SpeechPath.Vector128)
            for (; i + 4 <= n; i += 4) (Vector128.Load(x + i) + Vector128.Load(y + i)).Store(z + i);
#endif
        for (; i < n; i++) z[i] = x[i] + y[i];
    }

    public static void SwiGlu(float* gateUp, int half, float* output)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
        {
            for (; i + 8 <= half; i += 8)
            {
                var g = Avx.LoadVector256(gateUp + i);
                var u = Avx.LoadVector256(gateUp + half + i);
                Avx.Store(output + i, g / (Vector256<float>.One + VectorMath.Exp(-g)) * u);
            }
        }
        else if (Path == SpeechPath.Vector128)
        {
            for (; i + 4 <= half; i += 4)
            {
                var g = Vector128.Load(gateUp + i);
                var u = Vector128.Load(gateUp + half + i);
                (g / (Vector128<float>.One + VectorMath.Exp(-g)) * u).Store(output + i);
            }
        }
#endif
        for (; i < half; i++)
        {
            var g = gateUp[i];
            output[i] = g / (1f + VectorMath.Exp(-g)) * gateUp[half + i];
        }
    }

    public static void Silu(float* x, int n)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
            for (; i + 8 <= n; i += 8)
            {
                var g = Avx.LoadVector256(x + i);
                Avx.Store(x + i, g / (Vector256<float>.One + VectorMath.Exp(-g)));
            }
        else if (Path == SpeechPath.Vector128)
            for (; i + 4 <= n; i += 4)
            {
                var g = Vector128.Load(x + i);
                (g / (Vector128<float>.One + VectorMath.Exp(-g))).Store(x + i);
            }
#endif
        for (; i < n; i++) x[i] = x[i] / (1f + VectorMath.Exp(-x[i]));
    }

    public static void ExpInPlace(float* x, int n)
    {
        var i = 0;
#if NEEDLE_SIMD
        if (Path >= SpeechPath.Vector256)
            for (; i + 8 <= n; i += 8) Avx.Store(x + i, VectorMath.Exp(Avx.LoadVector256(x + i)));
        else if (Path == SpeechPath.Vector128)
            for (; i + 4 <= n; i += 4) VectorMath.Exp(Vector128.Load(x + i)).Store(x + i);
#endif
        for (; i < n; i++) x[i] = VectorMath.Exp(x[i]);
    }
}

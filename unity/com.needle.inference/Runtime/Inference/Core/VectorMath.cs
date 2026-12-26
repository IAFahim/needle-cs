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

internal static class VectorMath
{
    const float ExpHi = 88.3762626647949f;
    const float ExpLo = -87.3365447505531f;
    const float Log2E = 1.44269504088896341f;
    const float C1 = 0.693359375f;
    const float C2 = -2.12194440e-4f;
    const float P0 = 1.9875691500E-4f;
    const float P1 = 1.3981999507E-3f;
    const float P2 = 8.3334519073E-3f;
    const float P3 = 4.1665795894E-2f;
    const float P4 = 1.6666665459E-1f;
    const float P5 = 5.0000001201E-1f;

    const float FourOverPi = 1.27323954473516f;
    const float Dp1 = 0.78515625f;
    const float Dp2 = 2.4187564849853515625e-4f;
    const float Dp3 = 3.77489497744594108e-8f;
    const float S0 = -1.9515295891E-4f;
    const float S1 = 8.3321608736E-3f;
    const float S2 = -1.6666654611E-1f;
    const float K0 = 2.443315711809948E-005f;
    const float K1 = -1.388731625493765E-003f;
    const float K2 = 4.166664568298827E-002f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Exp(float x)
    {
        x = Math.Min(Math.Max(x, ExpLo), ExpHi);
        var fx = MathF.Floor(x * Log2E + 0.5f);
        x = x - fx * C1 - fx * C2;
        var z = x * x;
        var y = ((((P0 * x + P1) * x + P2) * x + P3) * x + P4) * x + P5;
        y = y * z + x + 1f;
        return y * BitConverter.Int32BitsToSingle(((int)fx + 127) << 23);
    }

    public static float Erf(float x)
    {
        x = Math.Min(Math.Max(x, -4f), 4f);
        var x2 = x * x;
        var p = x2 * -2.72614225801306e-10f + 2.77068142495902e-08f;
        p = p * x2 + -2.10102402082508e-06f;
        p = p * x2 + -5.69250639462346e-05f;
        p = p * x2 + -7.34990630326855e-04f;
        p = p * x2 + -2.95459980854025e-03f;
        p = p * x2 + -1.60960333262415e-02f;
        p *= x;
        var q = x2 * -1.45660718464996e-05f + -2.13374055278905e-04f;
        q = q * x2 + -1.68282697438203e-03f;
        q = q * x2 + -7.37332916720468e-03f;
        q = q * x2 + -1.42647390514189e-02f;
        return p / q;
    }

    public static void SinCos(float x, out float sin, out float cos)
    {
        var negative = x < 0;
        x = Math.Abs(x);
        var j = (int)(x * FourOverPi);
        j = (j + 1) & ~1;
        var y = (float)j;
        x = x - y * Dp1;
        x = x - y * Dp2;
        x = x - y * Dp3;
        var z = x * x;
        var c = ((K0 * z + K1) * z + K2) * z * z - 0.5f * z + 1f;
        var s = ((S0 * z + S1) * z + S2) * z * x + x;
        float ss, cc;
        if ((j & 2) == 0)
        {
            ss = s;
            cc = c;
        }
        else
        {
            ss = c;
            cc = s;
        }
        if (negative ^ ((j & 4) != 0)) ss = -ss;
        if ((~(j - 2) & 4) != 0) cc = -cc;
        sin = ss;
        cos = cc;
    }

    public static float Cos(float x)
    {
        SinCos(x, out _, out var c);
        return c;
    }

#if NEEDLE_SIMD
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Exp(Vector256<float> x)
    {
        x = Avx.Min(Avx.Max(x, Vector256.Create(ExpLo)), Vector256.Create(ExpHi));
        var fx = Avx.Floor(Fma.MultiplyAdd(x, Vector256.Create(Log2E), Vector256.Create(0.5f)));
        x = Fma.MultiplyAddNegated(fx, Vector256.Create(C1), x);
        x = Fma.MultiplyAddNegated(fx, Vector256.Create(C2), x);
        var z = x * x;
        var y = Fma.MultiplyAdd(Vector256.Create(P0), x, Vector256.Create(P1));
        y = Fma.MultiplyAdd(y, x, Vector256.Create(P2));
        y = Fma.MultiplyAdd(y, x, Vector256.Create(P3));
        y = Fma.MultiplyAdd(y, x, Vector256.Create(P4));
        y = Fma.MultiplyAdd(y, x, Vector256.Create(P5));
        y = Fma.MultiplyAdd(y, z, x) + Vector256<float>.One;
        var pow = Avx2.ShiftLeftLogical(Avx.ConvertToVector256Int32(fx) + Vector256.Create(127), 23).AsSingle();
        return y * pow;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Exp(Vector512<float> x)
    {
        x = Avx512F.Min(Avx512F.Max(x, Vector512.Create(ExpLo)), Vector512.Create(ExpHi));
        var fx = Avx512F.RoundScale(Avx512F.FusedMultiplyAdd(x, Vector512.Create(Log2E), Vector512.Create(0.5f)), 0x09);
        x = Avx512F.FusedMultiplyAddNegated(fx, Vector512.Create(C1), x);
        x = Avx512F.FusedMultiplyAddNegated(fx, Vector512.Create(C2), x);
        var z = x * x;
        var y = Avx512F.FusedMultiplyAdd(Vector512.Create(P0), x, Vector512.Create(P1));
        y = Avx512F.FusedMultiplyAdd(y, x, Vector512.Create(P2));
        y = Avx512F.FusedMultiplyAdd(y, x, Vector512.Create(P3));
        y = Avx512F.FusedMultiplyAdd(y, x, Vector512.Create(P4));
        y = Avx512F.FusedMultiplyAdd(y, x, Vector512.Create(P5));
        y = Avx512F.FusedMultiplyAdd(y, z, x) + Vector512<float>.One;
        var pow = Avx512F.ShiftLeftLogical(Avx512F.ConvertToVector512Int32(fx) + Vector512.Create(127), 23).AsSingle();
        return y * pow;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Exp(Vector128<float> x)
    {
        x = Vector128.Min(Vector128.Max(x, Vector128.Create(ExpLo)), Vector128.Create(ExpHi));
        var fx = Vector128.Floor(x * Vector128.Create(Log2E) + Vector128.Create(0.5f));
        x = x - fx * Vector128.Create(C1);
        x = x - fx * Vector128.Create(C2);
        var z = x * x;
        var y = Vector128.Create(P0) * x + Vector128.Create(P1);
        y = y * x + Vector128.Create(P2);
        y = y * x + Vector128.Create(P3);
        y = y * x + Vector128.Create(P4);
        y = y * x + Vector128.Create(P5);
        y = y * z + x + Vector128<float>.One;
        var pow = Vector128.ShiftLeft(Vector128.ConvertToInt32(fx) + Vector128.Create(127), 23).AsSingle();
        return y * pow;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SinCos(Vector256<float> x, out Vector256<float> sin, out Vector256<float> cos)
    {
        var signMask = Vector256.Create(unchecked((int)0x80000000)).AsSingle();
        var signSin = x & signMask;
        x = Avx.AndNot(signMask, x);
        var j = Avx.ConvertToVector256Int32WithTruncation(x * Vector256.Create(FourOverPi));
        j = (j + Vector256.Create(1)) & Vector256.Create(~1);
        var y = Avx.ConvertToVector256Single(j);
        var swapSin = Avx2.ShiftLeftLogical(j & Vector256.Create(4), 29).AsSingle();
        var polyMask = Avx2.CompareEqual(j & Vector256.Create(2), Vector256<int>.Zero).AsSingle();
        var signCos = Avx2.ShiftLeftLogical(Avx2.AndNot(j - Vector256.Create(2), Vector256.Create(4)), 29).AsSingle();
        signSin ^= swapSin;
        x = Fma.MultiplyAddNegated(y, Vector256.Create(Dp1), x);
        x = Fma.MultiplyAddNegated(y, Vector256.Create(Dp2), x);
        x = Fma.MultiplyAddNegated(y, Vector256.Create(Dp3), x);
        var z = x * x;
        var c = Fma.MultiplyAdd(Vector256.Create(K0), z, Vector256.Create(K1));
        c = Fma.MultiplyAdd(c, z, Vector256.Create(K2));
        c = c * z * z;
        c = Fma.MultiplyAddNegated(Vector256.Create(0.5f), z, c) + Vector256<float>.One;
        var s = Fma.MultiplyAdd(Vector256.Create(S0), z, Vector256.Create(S1));
        s = Fma.MultiplyAdd(s, z, Vector256.Create(S2));
        s = Fma.MultiplyAdd(s * z, x, x);
        sin = Avx.BlendVariable(c, s, polyMask) ^ signSin;
        cos = Avx.BlendVariable(s, c, polyMask) ^ signCos;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Cos(Vector256<float> x)
    {
        SinCos(x, out _, out var c);
        return c;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SinCos(Vector128<float> x, out Vector128<float> sin, out Vector128<float> cos)
    {
        var signMask = Vector128.Create(unchecked((int)0x80000000)).AsSingle();
        var signSin = x & signMask;
        x = Vector128.AndNot(x, signMask);
        var j = Vector128.ConvertToInt32(x * Vector128.Create(FourOverPi));
        j = (j + Vector128.Create(1)) & Vector128.Create(~1);
        var y = Vector128.ConvertToSingle(j);
        var swapSin = Vector128.ShiftLeft(j & Vector128.Create(4), 29).AsSingle();
        var polyMask = Vector128.Equals(j & Vector128.Create(2), Vector128<int>.Zero).AsSingle();
        var signCos = Vector128.ShiftLeft(Vector128.AndNot(Vector128.Create(4), j - Vector128.Create(2)), 29).AsSingle();
        signSin ^= swapSin;
        x = x - y * Vector128.Create(Dp1);
        x = x - y * Vector128.Create(Dp2);
        x = x - y * Vector128.Create(Dp3);
        var z = x * x;
        var c = (Vector128.Create(K0) * z + Vector128.Create(K1)) * z + Vector128.Create(K2);
        c = c * z * z - Vector128.Create(0.5f) * z + Vector128<float>.One;
        var s = (Vector128.Create(S0) * z + Vector128.Create(S1)) * z + Vector128.Create(S2);
        s = s * z * x + x;
        sin = Vector128.ConditionalSelect(polyMask, s, c) ^ signSin;
        cos = Vector128.ConditionalSelect(polyMask, c, s) ^ signCos;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> Cos(Vector128<float> x)
    {
        SinCos(x, out _, out var c);
        return c;
    }
#endif
}

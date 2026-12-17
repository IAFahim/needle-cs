#if NEEDLE_SIMD
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Needle;

// Int8 dot product strategy for the NEON codebook GEMV. The choice is a type parameter, so each
// instantiation's inner loops carry no per-call feature test.
internal interface INeonDot
{
    static abstract Vector128<int> Dot(Vector128<int> sum, Vector128<sbyte> weights, Vector128<sbyte> values);
}

internal readonly struct SdotNeonDot : INeonDot
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> sum, Vector128<sbyte> weights, Vector128<sbyte> values) =>
        Dp.DotProduct(sum, weights, values);
}

internal readonly struct WideningNeonDot : INeonDot
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> sum, Vector128<sbyte> weights, Vector128<sbyte> values)
    {
        var low = AdvSimd.MultiplyWideningLower(weights.GetLower(), values.GetLower());
        var high = AdvSimd.MultiplyWideningUpper(weights, values);
        sum = AdvSimd.AddPairwiseWideningAndAdd(sum, low);
        return AdvSimd.AddPairwiseWideningAndAdd(sum, high);
    }
}

// Codebook width as a type parameter, so the 2-bit and 4-bit loops compile without a per-group test.
internal interface INeonBits
{
    static abstract bool Two { get; }
}

internal readonly struct NeonTwoBits : INeonBits
{
    public static bool Two => true;
}

internal readonly struct NeonFourBits : INeonBits
{
    public static bool Two => false;
}

// Codebook weights as NEON table lookups. A 2-bit row byte holds four plane indices; its low nibble
// (planes 0 and 1) and high nibble (planes 2 and 3) each index a pair table, so one TBL yields
// sixteen weights. A 4-bit row byte holds two plane indices, each one TBL into the 16-entry codebook.
// The per-group integer dot products are exact (|sum| < 2^24), so their reduction order is free and
// every result is bit-identical to the original per-row kernel.
[SkipLocalsInit]
internal static unsafe class NeonGemv
{
    static readonly bool UseDotProduct = Dp.IsSupported && Environment.GetEnvironmentVariable("NEEDLE_NODP") == null;
    const int BiasTokens = 64;

    public static void MatMulRows(in Cq w, in Activations a, int tokens, float* y, int ldy, int rowStart, int rowEnd)
    {
        if (UseDotProduct)
        {
            if (w.Bits == 2) MatMulRows<SdotNeonDot, NeonTwoBits>(w, a, tokens, y, ldy, rowStart, rowEnd);
            else MatMulRows<SdotNeonDot, NeonFourBits>(w, a, tokens, y, ldy, rowStart, rowEnd);
        }
        else if (w.Bits == 2) MatMulRows<WideningNeonDot, NeonTwoBits>(w, a, tokens, y, ldy, rowStart, rowEnd);
        else MatMulRows<WideningNeonDot, NeonFourBits>(w, a, tokens, y, ldy, rowStart, rowEnd);
    }

    struct Tables
    {
        public Vector128<byte> First, Second, Nibble;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Tables MakeTables(in Cq w)
    {
        var book = AdvSimd.LoadVector128(w.Book->Bytes);
        Tables t;
        t.Nibble = Vector128.Create((byte)0x0F);
        if (w.Bits == 2)
        {
            t.First = AdvSimd.Arm64.VectorTableLookup(book, Vector128.Create((byte)0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3));
            t.Second = AdvSimd.Arm64.VectorTableLookup(book, Vector128.Create((byte)0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
        }
        else
        {
            t.First = book;
            t.Second = book;
        }
        return t;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Tables Center(in Tables t)
    {
        var bias = Vector128.Create((byte)Codebook.Bias);
        Tables centered;
        centered.First = AdvSimd.Subtract(t.First, bias);
        centered.Second = AdvSimd.Subtract(t.Second, bias);
        centered.Nibble = t.Nibble;
        return centered;
    }

    static void BiasDots(float* offsets, int groups, int* biasDots)
    {
        var g = 0;
        for (; g + 4 <= groups; g += 4)
            AdvSimd.Store(biasDots + g, AdvSimd.ConvertToInt32RoundToZero(AdvSimd.LoadVector128(offsets + g)));
        for (; g < groups; g++) biasDots[g] = (int)offsets[g];
    }

    static void BiasQuads4(float* offsets, int groups, int stride, int* biasQuads)
    {
        var o0 = offsets;
        var o1 = o0 + stride;
        var o2 = o1 + stride;
        var o3 = o2 + stride;
        var g = 0;
        for (; g + 4 <= groups; g += 4)
        {
            var r0 = AdvSimd.ConvertToInt32RoundToZero(AdvSimd.LoadVector128(o0 + g));
            var r1 = AdvSimd.ConvertToInt32RoundToZero(AdvSimd.LoadVector128(o1 + g));
            var r2 = AdvSimd.ConvertToInt32RoundToZero(AdvSimd.LoadVector128(o2 + g));
            var r3 = AdvSimd.ConvertToInt32RoundToZero(AdvSimd.LoadVector128(o3 + g));
            var t0 = AdvSimd.Arm64.ZipLow(r0, r1);
            var t1 = AdvSimd.Arm64.ZipHigh(r0, r1);
            var t2 = AdvSimd.Arm64.ZipLow(r2, r3);
            var t3 = AdvSimd.Arm64.ZipHigh(r2, r3);
            var dst = biasQuads + g * 4;
            AdvSimd.Store(dst, AdvSimd.Arm64.ZipLow(t0.AsInt64(), t2.AsInt64()).AsInt32());
            AdvSimd.Store(dst + 4, AdvSimd.Arm64.ZipHigh(t0.AsInt64(), t2.AsInt64()).AsInt32());
            AdvSimd.Store(dst + 8, AdvSimd.Arm64.ZipLow(t1.AsInt64(), t3.AsInt64()).AsInt32());
            AdvSimd.Store(dst + 12, AdvSimd.Arm64.ZipHigh(t1.AsInt64(), t3.AsInt64()).AsInt32());
        }
        for (; g < groups; g++)
        {
            var dst = biasQuads + g * 4;
            dst[0] = (int)o0[g];
            dst[1] = (int)o1[g];
            dst[2] = (int)o2[g];
            dst[3] = (int)o3[g];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<sbyte> Look(Vector128<byte> table, Vector128<byte> index) =>
        AdvSimd.Arm64.VectorTableLookup(table, index).AsSByte();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<short> ShortDot(Vector128<sbyte> first, Vector128<sbyte> firstValues, Vector128<sbyte> second, Vector128<sbyte> secondValues)
    {
        var sum = AdvSimd.MultiplyWideningUpper(first, firstValues);
        sum = AdvSimd.MultiplyWideningLowerAndAdd(sum, first.GetLower(), firstValues.GetLower());
        sum = AdvSimd.MultiplyWideningUpperAndAdd(sum, second, secondValues);
        return AdvSimd.MultiplyWideningLowerAndAdd(sum, second.GetLower(), secondValues.GetLower());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> ShortAdd(Vector128<int> sum, Vector128<sbyte> first, Vector128<sbyte> second, sbyte* x) =>
        AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(first, AdvSimd.LoadVector128(x), second, AdvSimd.LoadVector128(x + 32)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ShortPair(Vector128<sbyte> first0, Vector128<sbyte> second0, Vector128<sbyte> first1, Vector128<sbyte> second1, sbyte* x,
        ref Vector128<int> sum0, ref Vector128<int> sum1)
    {
        var firstValues = AdvSimd.LoadVector128(x);
        var secondValues = AdvSimd.LoadVector128(x + 32);
        var dot0 = AdvSimd.MultiplyWideningUpper(first0, firstValues);
        var dot1 = AdvSimd.MultiplyWideningUpper(first1, firstValues);
        var firstLow = firstValues.GetLower();
        dot0 = AdvSimd.MultiplyWideningLowerAndAdd(dot0, first0.GetLower(), firstLow);
        dot1 = AdvSimd.MultiplyWideningLowerAndAdd(dot1, first1.GetLower(), firstLow);
        dot0 = AdvSimd.MultiplyWideningUpperAndAdd(dot0, second0, secondValues);
        dot1 = AdvSimd.MultiplyWideningUpperAndAdd(dot1, second1, secondValues);
        var secondLow = secondValues.GetLower();
        dot0 = AdvSimd.MultiplyWideningLowerAndAdd(dot0, second0.GetLower(), secondLow);
        dot1 = AdvSimd.MultiplyWideningLowerAndAdd(dot1, second1.GetLower(), secondLow);
        sum0 = AdvSimd.AddPairwiseWideningAndAdd(sum0, dot0);
        sum1 = AdvSimd.AddPairwiseWideningAndAdd(sum1, dot1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ShortTwo(Vector128<sbyte> first, Vector128<sbyte> second, sbyte* x0, sbyte* x1, ref Vector128<int> sum0, ref Vector128<int> sum1)
    {
        var firstValues0 = AdvSimd.LoadVector128(x0);
        var firstValues1 = AdvSimd.LoadVector128(x1);
        var dot0 = AdvSimd.MultiplyWideningUpper(first, firstValues0);
        var dot1 = AdvSimd.MultiplyWideningUpper(first, firstValues1);
        var firstLow = first.GetLower();
        dot0 = AdvSimd.MultiplyWideningLowerAndAdd(dot0, firstLow, firstValues0.GetLower());
        dot1 = AdvSimd.MultiplyWideningLowerAndAdd(dot1, firstLow, firstValues1.GetLower());
        var secondValues0 = AdvSimd.LoadVector128(x0 + 32);
        var secondValues1 = AdvSimd.LoadVector128(x1 + 32);
        dot0 = AdvSimd.MultiplyWideningUpperAndAdd(dot0, second, secondValues0);
        dot1 = AdvSimd.MultiplyWideningUpperAndAdd(dot1, second, secondValues1);
        var secondLow = second.GetLower();
        dot0 = AdvSimd.MultiplyWideningLowerAndAdd(dot0, secondLow, secondValues0.GetLower());
        dot1 = AdvSimd.MultiplyWideningLowerAndAdd(dot1, secondLow, secondValues1.GetLower());
        sum0 = AdvSimd.AddPairwiseWideningAndAdd(sum0, dot0);
        sum1 = AdvSimd.AddPairwiseWideningAndAdd(sum1, dot1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> CenteredRow2(byte* packed, Vector128<byte> first, Vector128<byte> second, Vector128<byte> nibble,
        Vector128<sbyte> x0, Vector128<sbyte> x1, Vector128<sbyte> x2, Vector128<sbyte> x3,
        Vector128<sbyte> x4, Vector128<sbyte> x5, Vector128<sbyte> x6, Vector128<sbyte> x7)
    {
        var s0 = AdvSimd.LoadVector128(packed);
        var s1 = AdvSimd.LoadVector128(packed + 16);
        var lo0 = AdvSimd.And(s0, nibble);
        var hi0 = AdvSimd.ShiftRightLogical(s0, 4);
        var lo1 = AdvSimd.And(s1, nibble);
        var hi1 = AdvSimd.ShiftRightLogical(s1, 4);
        var sum = AdvSimd.AddPairwiseWidening(ShortDot(Look(first, lo0), x0, Look(second, lo0), x2));
        sum = AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(first, lo1), x1, Look(second, lo1), x3));
        sum = AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(first, hi0), x4, Look(second, hi0), x6));
        return AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(first, hi1), x5, Look(second, hi1), x7));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> CenteredRow4(byte* packed, Vector128<byte> book, Vector128<byte> nibble,
        Vector128<sbyte> x0, Vector128<sbyte> x1, Vector128<sbyte> x2, Vector128<sbyte> x3,
        Vector128<sbyte> x4, Vector128<sbyte> x5, Vector128<sbyte> x6, Vector128<sbyte> x7)
    {
        var s0 = AdvSimd.LoadVector128(packed);
        var s1 = AdvSimd.LoadVector128(packed + 16);
        var s2 = AdvSimd.LoadVector128(packed + 32);
        var s3 = AdvSimd.LoadVector128(packed + 48);
        var sum = AdvSimd.AddPairwiseWidening(ShortDot(Look(book, AdvSimd.And(s0, nibble)), x0, Look(book, AdvSimd.ShiftRightLogical(s0, 4)), x2));
        sum = AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(book, AdvSimd.And(s1, nibble)), x1, Look(book, AdvSimd.ShiftRightLogical(s1, 4)), x3));
        sum = AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(book, AdvSimd.And(s2, nibble)), x4, Look(book, AdvSimd.ShiftRightLogical(s2, 4)), x6));
        return AdvSimd.AddPairwiseWideningAndAdd(sum, ShortDot(Look(book, AdvSimd.And(s3, nibble)), x5, Look(book, AdvSimd.ShiftRightLogical(s3, 4)), x7));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Row2<TDot>(byte* packed, Vector128<byte> first, Vector128<byte> second, Vector128<byte> nibble,
        Vector128<sbyte> x0, Vector128<sbyte> x1, Vector128<sbyte> x2, Vector128<sbyte> x3,
        Vector128<sbyte> x4, Vector128<sbyte> x5, Vector128<sbyte> x6, Vector128<sbyte> x7)
        where TDot : struct, INeonDot
    {
        var s0 = AdvSimd.LoadVector128(packed);
        var s1 = AdvSimd.LoadVector128(packed + 16);
        var lo0 = AdvSimd.And(s0, nibble);
        var hi0 = AdvSimd.ShiftRightLogical(s0, 4);
        var lo1 = AdvSimd.And(s1, nibble);
        var hi1 = AdvSimd.ShiftRightLogical(s1, 4);
        var sum = TDot.Dot(Vector128<int>.Zero, Look(first, lo0), x0);
        var other = TDot.Dot(Vector128<int>.Zero, Look(first, lo1), x1);
        sum = TDot.Dot(sum, Look(second, lo0), x2);
        other = TDot.Dot(other, Look(second, lo1), x3);
        sum = TDot.Dot(sum, Look(first, hi0), x4);
        other = TDot.Dot(other, Look(first, hi1), x5);
        sum = TDot.Dot(sum, Look(second, hi0), x6);
        other = TDot.Dot(other, Look(second, hi1), x7);
        return AdvSimd.Add(sum, other);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Row4<TDot>(byte* packed, Vector128<byte> first, Vector128<byte> nibble,
        Vector128<sbyte> x0, Vector128<sbyte> x1, Vector128<sbyte> x2, Vector128<sbyte> x3,
        Vector128<sbyte> x4, Vector128<sbyte> x5, Vector128<sbyte> x6, Vector128<sbyte> x7)
        where TDot : struct, INeonDot
    {
        var s0 = AdvSimd.LoadVector128(packed);
        var s1 = AdvSimd.LoadVector128(packed + 16);
        var s2 = AdvSimd.LoadVector128(packed + 32);
        var s3 = AdvSimd.LoadVector128(packed + 48);
        var sum = TDot.Dot(Vector128<int>.Zero, Look(first, AdvSimd.And(s0, nibble)), x0);
        var other = TDot.Dot(Vector128<int>.Zero, Look(first, AdvSimd.And(s1, nibble)), x1);
        sum = TDot.Dot(sum, Look(first, AdvSimd.ShiftRightLogical(s0, 4)), x2);
        other = TDot.Dot(other, Look(first, AdvSimd.ShiftRightLogical(s1, 4)), x3);
        sum = TDot.Dot(sum, Look(first, AdvSimd.And(s2, nibble)), x4);
        other = TDot.Dot(other, Look(first, AdvSimd.And(s3, nibble)), x5);
        sum = TDot.Dot(sum, Look(first, AdvSimd.ShiftRightLogical(s2, 4)), x6);
        other = TDot.Dot(other, Look(first, AdvSimd.ShiftRightLogical(s3, 4)), x7);
        return AdvSimd.Add(sum, other);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Row<TDot, TBits>(byte* packed, Vector128<byte> first, Vector128<byte> second, Vector128<byte> nibble,
        Vector128<sbyte> x0, Vector128<sbyte> x1, Vector128<sbyte> x2, Vector128<sbyte> x3,
        Vector128<sbyte> x4, Vector128<sbyte> x5, Vector128<sbyte> x6, Vector128<sbyte> x7)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits =>
        typeof(TDot) == typeof(WideningNeonDot)
            ? TBits.Two ? CenteredRow2(packed, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7) : CenteredRow4(packed, first, nibble, x0, x1, x2, x3, x4, x5, x6, x7)
            : TBits.Two ? Row2<TDot>(packed, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7) : Row4<TDot>(packed, first, nibble, x0, x1, x2, x3, x4, x5, x6, x7);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Sums(Vector128<int> s0, Vector128<int> s1, Vector128<int> s2, Vector128<int> s3) =>
        AdvSimd.Arm64.AddPairwise(AdvSimd.Arm64.AddPairwise(s0, s1), AdvSimd.Arm64.AddPairwise(s2, s3));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Totals<TDot>(Vector128<int> s0, Vector128<int> s1, Vector128<int> s2, Vector128<int> s3, int* biasQuads)
        where TDot : struct, INeonDot =>
        AdvSimd.ConvertToSingle(typeof(TDot) == typeof(WideningNeonDot)
            ? AdvSimd.Add(Sums(s0, s1, s2, s3), AdvSimd.LoadVector128(biasQuads))
            : Sums(s0, s1, s2, s3));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static int Total(Vector128<int> s) => AdvSimd.Arm64.AddAcross(s).ToScalar();

    static void Interleave4(float* source, int stride, float* destination)
    {
        for (var g = 0; g < stride; g += 4)
        {
            var r0 = AdvSimd.LoadVector128(source + g);
            var r1 = AdvSimd.LoadVector128(source + stride + g);
            var r2 = AdvSimd.LoadVector128(source + 2 * stride + g);
            var r3 = AdvSimd.LoadVector128(source + 3 * stride + g);
            StoreQuadTranspose(destination + g * 4, r0, r1, r2, r3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void StoreQuadTranspose(float* destination, Vector128<float> f0, Vector128<float> f1, Vector128<float> f2, Vector128<float> f3)
    {
        var t0 = AdvSimd.Arm64.ZipLow(f0, f1);
        var t1 = AdvSimd.Arm64.ZipHigh(f0, f1);
        var t2 = AdvSimd.Arm64.ZipLow(f2, f3);
        var t3 = AdvSimd.Arm64.ZipHigh(f2, f3);
        AdvSimd.Store(destination, AdvSimd.Arm64.ZipLow(t0.AsDouble(), t2.AsDouble()).AsSingle());
        AdvSimd.Store(destination + 4, AdvSimd.Arm64.ZipHigh(t0.AsDouble(), t2.AsDouble()).AsSingle());
        AdvSimd.Store(destination + 8, AdvSimd.Arm64.ZipLow(t1.AsDouble(), t3.AsDouble()).AsSingle());
        AdvSimd.Store(destination + 12, AdvSimd.Arm64.ZipHigh(t1.AsDouble(), t3.AsDouble()).AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> Factors4(ushort* norms, int groups, float byteScale, float* scales, float* offsets, float* quads)
    {
        var multiplier = Vector128.Create(byteScale);
        var mask = Vector128.Create(0x7FFFu);
        var signMask = Vector128.Create(0x8000u);
        var rebase = Vector128.Create(5.192296858534828e33f);
        var vectorGroups = groups & ~3;
        var b0 = Vector128<float>.Zero;
        var b1 = b0;
        var b2 = b0;
        var b3 = b0;
        var n0 = norms;
        var n1 = n0 + groups;
        var n2 = n1 + groups;
        var n3 = n2 + groups;
        for (var v = 0; v < vectorGroups; v += 4)
        {
            var sc = AdvSimd.LoadVector128(scales + v);
            var of = AdvSimd.LoadVector128(offsets + v);
            var f0 = AdvSimd.Multiply(ConvertHalf4(n0 + v, mask, signMask, rebase, multiplier), sc);
            var f1 = AdvSimd.Multiply(ConvertHalf4(n1 + v, mask, signMask, rebase, multiplier), sc);
            var f2 = AdvSimd.Multiply(ConvertHalf4(n2 + v, mask, signMask, rebase, multiplier), sc);
            var f3 = AdvSimd.Multiply(ConvertHalf4(n3 + v, mask, signMask, rebase, multiplier), sc);
            b0 = AdvSimd.FusedMultiplyAdd(b0, f0, of);
            b1 = AdvSimd.FusedMultiplyAdd(b1, f1, of);
            b2 = AdvSimd.FusedMultiplyAdd(b2, f2, of);
            b3 = AdvSimd.FusedMultiplyAdd(b3, f3, of);
            StoreQuadTranspose(quads + v * 4, f0, f1, f2, f3);
        }
        if (vectorGroups < groups)
        {
            var left = groups - vectorGroups;
            var sc = Neon.Partial(scales + vectorGroups, left);
            var of = Neon.Partial(offsets + vectorGroups, left);
            var f0 = AdvSimd.Multiply(TailRowFactor(n0, vectorGroups, groups, multiplier, byteScale), sc);
            var f1 = AdvSimd.Multiply(TailRowFactor(n1, vectorGroups, groups, multiplier, byteScale), sc);
            var f2 = AdvSimd.Multiply(TailRowFactor(n2, vectorGroups, groups, multiplier, byteScale), sc);
            var f3 = AdvSimd.Multiply(TailRowFactor(n3, vectorGroups, groups, multiplier, byteScale), sc);
            b0 = AdvSimd.FusedMultiplyAdd(b0, f0, of);
            b1 = AdvSimd.FusedMultiplyAdd(b1, f1, of);
            b2 = AdvSimd.FusedMultiplyAdd(b2, f2, of);
            b3 = AdvSimd.FusedMultiplyAdd(b3, f3, of);
            StoreQuadTranspose(quads + vectorGroups * 4, f0, f1, f2, f3);
        }
        return AdvSimd.Arm64.AddPairwise(AdvSimd.Arm64.AddPairwise(b0, b1), AdvSimd.Arm64.AddPairwise(b2, b3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> ConvertHalf4(ushort* source, Vector128<uint> mask, Vector128<uint> signMask, Vector128<float> rebase, Vector128<float> multiplier)
    {
        var wide = AdvSimd.ZeroExtendWideningLower(AdvSimd.LoadVector64(source));
        var magnitude = AdvSimd.And(wide, mask);
        var sign = AdvSimd.ShiftLeftLogical(AdvSimd.And(wide, signMask), 16);
        var rebased = AdvSimd.Multiply(AdvSimd.ShiftLeftLogical(magnitude, 13).AsSingle(), rebase);
        return AdvSimd.Multiply(AdvSimd.Or(rebased.AsUInt32(), sign).AsSingle(), multiplier);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> TailRowFactor(ushort* norms, int v, int groups, Vector128<float> multiplier, float byteScale)
    {
        if (groups >= 4) return AdvSimd.Multiply(Neon.HalfTail(norms, groups), multiplier);
        return Vector128.Create(
            v < groups ? Scalar.HalfToSingle(norms[v]) * byteScale : 0f,
            v + 1 < groups ? Scalar.HalfToSingle(norms[v + 1]) * byteScale : 0f,
            v + 2 < groups ? Scalar.HalfToSingle(norms[v + 2]) * byteScale : 0f,
            v + 3 < groups ? Scalar.HalfToSingle(norms[v + 3]) * byteScale : 0f);
    }

    static void MatMulRows<TDot, TBits>(in Cq w, in Activations a, int tokens, float* y, int ldy, int rowStart, int rowEnd)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits
    {
        var stride = a.Stride;
        var rowFactors = stackalloc float[stride * 4];
        var scaled = stackalloc float[stride * 8];
        var quads = stackalloc float[stride * 8];
        var t = MakeTables(w);
        var rowTables = typeof(TDot) == typeof(WideningNeonDot) ? Center(t) : t;
        var biasDots = stackalloc int[stride * 2];
        var full = tokens & ~3;
        if (typeof(TDot) == typeof(WideningNeonDot))
        {
            if (full > 0) CenteredTiles<TBits>(w, a, full, y, ldy, rowStart, rowEnd, rowFactors, scaled, quads, rowTables);
        }
        else if (full > 0)
        {
            var n = rowStart;
            for (; n + 2 <= rowEnd; n += 2)
                for (var token = 0; token < full; token += 4)
                    Pair<TDot, TBits>(w, n, a, token, rowFactors, scaled, quads, y + (long)token * ldy + n, ldy, t, null);
            for (; n < rowEnd; n++)
                for (var token = 0; token < full; token += 4)
                    Tile<TDot, TBits>(w, n, a, token, rowFactors, scaled, quads, y + (long)token * ldy + n, ldy, t, null);
        }
        if (typeof(TDot) == typeof(WideningNeonDot) && tokens - full >= 2)
        {
            BiasDots(a.Offsets + full * stride, w.Groups, biasDots);
            BiasDots(a.Offsets + (full + 1) * stride, w.Groups, biasDots + stride);
            for (var n = rowStart; n < rowEnd; n++)
                Tile2<TBits>(w, n, a, full, rowFactors, scaled, y + (long)full * ldy + n, ldy, rowTables, biasDots);
            full += 2;
        }
        for (var token = full; token < tokens; token++)
        {
            var yToken = y + (long)token * ldy;
            if (typeof(TDot) == typeof(WideningNeonDot)) BiasDots(a.Offsets + token * stride, w.Groups, biasDots);
            var n = rowStart;
            for (; n + 4 <= rowEnd; n += 4)
                Block<TDot, TBits>(w, n, a, token, quads, yToken + n, rowTables, biasDots);
            for (; n < rowEnd; n++)
                yToken[n] = Single<TDot, TBits>(w, n, a, token, rowFactors, scaled, rowTables, biasDots);
        }
    }

    static void CenteredTiles<TBits>(in Cq w, in Activations a, int full, float* y, int ldy, int rowStart, int rowEnd,
        float* rowFactors, float* scaled, float* quads, in Tables centered)
        where TBits : struct, INeonBits
    {
        var stride = a.Stride;
        var groups = w.Groups;
        var tileBias = stackalloc int[stride * Math.Min(full, BiasTokens)];
        for (var first = 0; first < full; first += BiasTokens)
        {
            var last = Math.Min(full, first + BiasTokens);
            for (var token = first; token < last; token += 4)
                BiasQuads4(a.Offsets + token * stride, groups, stride, tileBias + (token - first) * stride);
            var n = rowStart;
            for (; n + 2 <= rowEnd; n += 2)
                for (var token = first; token < last; token += 4)
                    Pair<WideningNeonDot, TBits>(w, n, a, token, rowFactors, scaled, quads, y + (long)token * ldy + n, ldy, centered, tileBias + (token - first) * stride);
            for (; n < rowEnd; n++)
                for (var token = first; token < last; token += 4)
                    Tile<WideningNeonDot, TBits>(w, n, a, token, rowFactors, scaled, quads, y + (long)token * ldy + n, ldy, centered, tileBias + (token - first) * stride);
        }
    }

    static void Block<TDot, TBits>(in Cq w, int row, in Activations a, int token, float* quads, float* y, in Tables t, int* biasDots)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits
    {
        var groups = w.Groups;
        var stride = a.Stride;
        var byteScale = w.Book->ByteScale;
        var norms = w.Norms + (long)row * groups;
        var scales = a.Scales + token * stride;
        var offsets = a.Offsets + token * stride;
        var bias = Factors4(norms, groups, byteScale, scales, offsets, quads);
        var rowBytes = w.RowBytes;
        var groupBytes = TBits.Two ? 32 : 64;
        var p0 = w.Indices + (long)row * rowBytes;
        var p1 = p0 + rowBytes;
        var p2 = p1 + rowBytes;
        var p3 = p2 + rowBytes;
        var values = a.Values + (long)token * a.Cols;
        var first = t.First;
        var second = t.Second;
        var nibble = t.Nibble;
        var accumulator = Vector128<float>.Zero;
        for (var g = 0; g < groups; g++)
        {
            var x = values + g * Cq.GroupSize;
            var x0 = AdvSimd.LoadVector128(x);
            var x1 = AdvSimd.LoadVector128(x + 16);
            var x2 = AdvSimd.LoadVector128(x + 32);
            var x3 = AdvSimd.LoadVector128(x + 48);
            var x4 = AdvSimd.LoadVector128(x + 64);
            var x5 = AdvSimd.LoadVector128(x + 80);
            var x6 = AdvSimd.LoadVector128(x + 96);
            var x7 = AdvSimd.LoadVector128(x + 112);
            var offset = g * groupBytes;
            var s0 = Row<TDot, TBits>(p0 + offset, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7);
            var s1 = Row<TDot, TBits>(p1 + offset, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7);
            var s2 = Row<TDot, TBits>(p2 + offset, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7);
            var s3 = Row<TDot, TBits>(p3 + offset, first, second, nibble, x0, x1, x2, x3, x4, x5, x6, x7);
            var sums = Sums(s0, s1, s2, s3);
            if (typeof(TDot) == typeof(WideningNeonDot)) sums = AdvSimd.Add(sums, Vector128.Create(biasDots[g]));
            accumulator = AdvSimd.Add(accumulator, AdvSimd.Multiply(AdvSimd.ConvertToSingle(sums), AdvSimd.LoadVector128(quads + g * 4)));
        }
        AdvSimd.Store(y, AdvSimd.Subtract(accumulator, bias));
    }

    static float Single<TDot, TBits>(in Cq w, int row, in Activations a, int token, float* rowFactors, float* scaled, in Tables t, int* biasDots)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits
    {
        var groups = w.Groups;
        var stride = a.Stride;
        Neon.LoadFactors(w.Norms + (long)row * groups, groups, w.Book->ByteScale, rowFactors);
        var bias = Neon.ScaleFactors(rowFactors, scaled, a.Scales + token * stride, a.Offsets + token * stride, a.Groups);
        var rowBytes = w.RowBytes;
        var groupBytes = TBits.Two ? 32 : 64;
        var packed = w.Indices + (long)row * rowBytes;
        var values = a.Values + (long)token * a.Cols;
        var first = t.First;
        var second = t.Second;
        var nibble = t.Nibble;
        var accumulator = 0f;
        for (var g = 0; g < groups; g++)
        {
            var x = values + g * Cq.GroupSize;
            var sum = Row<TDot, TBits>(packed + g * groupBytes, first, second, nibble,
                AdvSimd.LoadVector128(x), AdvSimd.LoadVector128(x + 16), AdvSimd.LoadVector128(x + 32), AdvSimd.LoadVector128(x + 48),
                AdvSimd.LoadVector128(x + 64), AdvSimd.LoadVector128(x + 80), AdvSimd.LoadVector128(x + 96), AdvSimd.LoadVector128(x + 112));
            var total = AdvSimd.Arm64.AddAcross(sum).ToScalar();
            if (typeof(TDot) == typeof(WideningNeonDot)) total += biasDots[g];
            accumulator += total * scaled[g];
        }
        return accumulator - bias;
    }

    static void Pair<TDot, TBits>(in Cq w, int row, in Activations a, int token, float* rowFactors, float* scaled, float* quads, float* y, int ldy, in Tables t, int* biasQuads)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits
    {
        var groups = w.Groups;
        var stride = a.Stride;
        var cols = a.Cols;
        var byteScale = w.Book->ByteScale;
        var norms = w.Norms + (long)row * groups;
        Neon.LoadFactors(norms, groups, byteScale, rowFactors);
        Neon.LoadFactors(norms + groups, groups, byteScale, rowFactors + stride);
        var scales = a.Scales + token * stride;
        var offsets = a.Offsets + token * stride;
        var bias0 = Vector128.Create(
            Neon.ScaleFactors(rowFactors, scaled, scales, offsets, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + stride, scales + stride, offsets + stride, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + 2 * stride, scales + 2 * stride, offsets + 2 * stride, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + 3 * stride, scales + 3 * stride, offsets + 3 * stride, a.Groups));
        var bias1 = Vector128.Create(
            Neon.ScaleFactors(rowFactors + stride, scaled + 4 * stride, scales, offsets, a.Groups),
            Neon.ScaleFactors(rowFactors + stride, scaled + 5 * stride, scales + stride, offsets + stride, a.Groups),
            Neon.ScaleFactors(rowFactors + stride, scaled + 6 * stride, scales + 2 * stride, offsets + 2 * stride, a.Groups),
            Neon.ScaleFactors(rowFactors + stride, scaled + 7 * stride, scales + 3 * stride, offsets + 3 * stride, a.Groups));
        Interleave4(scaled, stride, quads);
        Interleave4(scaled + 4 * stride, stride, quads + 4 * stride);
        var rowBytes = w.RowBytes;
        var groupBytes = TBits.Two ? 32 : 64;
        var r0 = w.Indices + (long)row * rowBytes;
        var r1 = r0 + rowBytes;
        var v0 = a.Values + (long)token * cols;
        var v1 = v0 + cols;
        var v2 = v1 + cols;
        var v3 = v2 + cols;
        var first = t.First;
        var second = t.Second;
        var nibble = t.Nibble;
        var two = TBits.Two;
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        for (var g = 0; g < groups; g++)
        {
            var s00 = Vector128<int>.Zero; var s01 = s00; var s02 = s00; var s03 = s00;
            var s10 = s00; var s11 = s00; var s12 = s00; var s13 = s00;
            var offset = g * groupBytes;
            var col = g * Cq.GroupSize;
            if (two)
            {
                for (var half = 0; half < 2; half++)
                {
                    var a0 = AdvSimd.LoadVector128(r0 + offset + half * 16);
                    var a1 = AdvSimd.LoadVector128(r1 + offset + half * 16);
                    var lo0 = AdvSimd.And(a0, nibble);
                    var lo1 = AdvSimd.And(a1, nibble);
                    var hi0 = AdvSimd.ShiftRightLogical(a0, 4);
                    var hi1 = AdvSimd.ShiftRightLogical(a1, 4);
                    var c = col + half * 16;
                    if (typeof(TDot) == typeof(WideningNeonDot))
                    {
                        var x0 = v0 + c;
                        var x1 = v1 + c;
                        var x2 = v2 + c;
                        var x3 = v3 + c;
                        ShortQuad(Look(first, lo0), Look(second, lo0), Look(first, lo1), Look(second, lo1), x0, x1, x2, x3, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                        ShortQuad(Look(first, hi0), Look(second, hi0), Look(first, hi1), Look(second, hi1), x0 + 64, x1 + 64, x2 + 64, x3 + 64, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                    }
                    else
                    {
                        Quad<TDot>(Look(first, lo0), Look(first, lo1), v0 + c, v1 + c, v2 + c, v3 + c, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                        Quad<TDot>(Look(second, lo0), Look(second, lo1), v0 + c + 32, v1 + c + 32, v2 + c + 32, v3 + c + 32, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                        Quad<TDot>(Look(first, hi0), Look(first, hi1), v0 + c + 64, v1 + c + 64, v2 + c + 64, v3 + c + 64, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                        Quad<TDot>(Look(second, hi0), Look(second, hi1), v0 + c + 96, v1 + c + 96, v2 + c + 96, v3 + c + 96, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                    }
                }
            }
            else
            {
                for (var q = 0; q < 4; q++)
                {
                    var a0 = AdvSimd.LoadVector128(r0 + offset + q * 16);
                    var a1 = AdvSimd.LoadVector128(r1 + offset + q * 16);
                    var c = col + (q >> 1) * 64 + (q & 1) * 16;
                    if (typeof(TDot) == typeof(WideningNeonDot))
                    {
                        ShortQuad(Look(first, AdvSimd.And(a0, nibble)), Look(first, AdvSimd.ShiftRightLogical(a0, 4)),
                            Look(first, AdvSimd.And(a1, nibble)), Look(first, AdvSimd.ShiftRightLogical(a1, 4)),
                            v0 + c, v1 + c, v2 + c, v3 + c, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                    }
                    else
                    {
                        Quad<TDot>(Look(first, AdvSimd.And(a0, nibble)), Look(first, AdvSimd.And(a1, nibble)), v0 + c, v1 + c, v2 + c, v3 + c, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                        Quad<TDot>(Look(first, AdvSimd.ShiftRightLogical(a0, 4)), Look(first, AdvSimd.ShiftRightLogical(a1, 4)), v0 + c + 32, v1 + c + 32, v2 + c + 32, v3 + c + 32, ref s00, ref s01, ref s02, ref s03, ref s10, ref s11, ref s12, ref s13);
                    }
                }
            }
            acc0 = AdvSimd.Add(acc0, AdvSimd.Multiply(Totals<TDot>(s00, s01, s02, s03, biasQuads + g * 4), AdvSimd.LoadVector128(quads + g * 4)));
            acc1 = AdvSimd.Add(acc1, AdvSimd.Multiply(Totals<TDot>(s10, s11, s12, s13, biasQuads + g * 4), AdvSimd.LoadVector128(quads + 4 * stride + g * 4)));
        }
        var out0 = AdvSimd.Subtract(acc0, bias0);
        var out1 = AdvSimd.Subtract(acc1, bias1);
        y[0] = out0.GetElement(0);
        y[ldy] = out0.GetElement(1);
        y[2 * ldy] = out0.GetElement(2);
        y[3 * ldy] = out0.GetElement(3);
        y[1] = out1.GetElement(0);
        y[ldy + 1] = out1.GetElement(1);
        y[2 * ldy + 1] = out1.GetElement(2);
        y[3 * ldy + 1] = out1.GetElement(3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Quad<TDot>(Vector128<sbyte> w0, Vector128<sbyte> w1, sbyte* x0, sbyte* x1, sbyte* x2, sbyte* x3,
        ref Vector128<int> s00, ref Vector128<int> s01, ref Vector128<int> s02, ref Vector128<int> s03,
        ref Vector128<int> s10, ref Vector128<int> s11, ref Vector128<int> s12, ref Vector128<int> s13)
        where TDot : struct, INeonDot
    {
        var a0 = AdvSimd.LoadVector128(x0);
        var a1 = AdvSimd.LoadVector128(x1);
        var a2 = AdvSimd.LoadVector128(x2);
        var a3 = AdvSimd.LoadVector128(x3);
        s00 = TDot.Dot(s00, w0, a0);
        s01 = TDot.Dot(s01, w0, a1);
        s02 = TDot.Dot(s02, w0, a2);
        s03 = TDot.Dot(s03, w0, a3);
        s10 = TDot.Dot(s10, w1, a0);
        s11 = TDot.Dot(s11, w1, a1);
        s12 = TDot.Dot(s12, w1, a2);
        s13 = TDot.Dot(s13, w1, a3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ShortQuad(Vector128<sbyte> first0, Vector128<sbyte> second0, Vector128<sbyte> first1, Vector128<sbyte> second1,
        sbyte* x0, sbyte* x1, sbyte* x2, sbyte* x3,
        ref Vector128<int> s00, ref Vector128<int> s01, ref Vector128<int> s02, ref Vector128<int> s03,
        ref Vector128<int> s10, ref Vector128<int> s11, ref Vector128<int> s12, ref Vector128<int> s13)
    {
        ShortPair(first0, second0, first1, second1, x0, ref s00, ref s10);
        ShortPair(first0, second0, first1, second1, x1, ref s01, ref s11);
        ShortPair(first0, second0, first1, second1, x2, ref s02, ref s12);
        ShortPair(first0, second0, first1, second1, x3, ref s03, ref s13);
    }

    static void Tile2<TBits>(in Cq w, int row, in Activations a, int token, float* rowFactors, float* scaled, float* y, int ldy, in Tables centered, int* biasDots)
        where TBits : struct, INeonBits
    {
        var groups = w.Groups;
        var stride = a.Stride;
        Neon.LoadFactors(w.Norms + (long)row * groups, groups, w.Book->ByteScale, rowFactors);
        var scales = a.Scales + token * stride;
        var offsets = a.Offsets + token * stride;
        var scaled1 = scaled + stride;
        var bias0 = Neon.ScaleFactors(rowFactors, scaled, scales, offsets, a.Groups);
        var bias1 = Neon.ScaleFactors(rowFactors, scaled1, scales + stride, offsets + stride, a.Groups);
        var packed = w.Indices + (long)row * w.RowBytes;
        var groupBytes = TBits.Two ? 32 : 64;
        var values0 = a.Values + (long)token * a.Cols;
        var values1 = values0 + a.Cols;
        var first = centered.First;
        var second = centered.Second;
        var nibble = centered.Nibble;
        var acc0 = 0f;
        var acc1 = 0f;
        for (var g = 0; g < groups; g++)
        {
            var sum0 = Vector128<int>.Zero;
            var sum1 = Vector128<int>.Zero;
            var source = packed + g * groupBytes;
            var x0 = values0 + g * Cq.GroupSize;
            var x1 = values1 + g * Cq.GroupSize;
            if (TBits.Two)
            {
                for (var half = 0; half < 32; half += 16)
                {
                    var indices = AdvSimd.LoadVector128(source + half);
                    var low = AdvSimd.And(indices, nibble);
                    var high = AdvSimd.ShiftRightLogical(indices, 4);
                    ShortTwo(Look(first, low), Look(second, low), x0 + half, x1 + half, ref sum0, ref sum1);
                    ShortTwo(Look(first, high), Look(second, high), x0 + half + 64, x1 + half + 64, ref sum0, ref sum1);
                }
            }
            else
            {
                for (var q = 0; q < 4; q++)
                {
                    var indices = AdvSimd.LoadVector128(source + q * 16);
                    var column = (q >> 1) * 64 + (q & 1) * 16;
                    ShortTwo(Look(first, AdvSimd.And(indices, nibble)), Look(first, AdvSimd.ShiftRightLogical(indices, 4)),
                        x0 + column, x1 + column, ref sum0, ref sum1);
                }
            }
            acc0 += (Total(sum0) + biasDots[g]) * scaled[g];
            acc1 += (Total(sum1) + biasDots[stride + g]) * scaled1[g];
        }
        y[0] = acc0 - bias0;
        y[ldy] = acc1 - bias1;
    }

    static void Tile<TDot, TBits>(in Cq w, int row, in Activations a, int token, float* rowFactors, float* scaled, float* quads, float* y, int ldy, in Tables t, int* biasQuads)
        where TDot : struct, INeonDot
        where TBits : struct, INeonBits
    {
        var groups = w.Groups;
        var stride = a.Stride;
        var cols = a.Cols;
        Neon.LoadFactors(w.Norms + (long)row * groups, groups, w.Book->ByteScale, rowFactors);
        var scales = a.Scales + token * stride;
        var offsets = a.Offsets + token * stride;
        var bias = Vector128.Create(
            Neon.ScaleFactors(rowFactors, scaled, scales, offsets, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + stride, scales + stride, offsets + stride, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + 2 * stride, scales + 2 * stride, offsets + 2 * stride, a.Groups),
            Neon.ScaleFactors(rowFactors, scaled + 3 * stride, scales + 3 * stride, offsets + 3 * stride, a.Groups));
        Interleave4(scaled, stride, quads);
        var rowBytes = w.RowBytes;
        var groupBytes = TBits.Two ? 32 : 64;
        var packed = w.Indices + (long)row * rowBytes;
        var v0 = a.Values + (long)token * cols;
        var v1 = v0 + cols;
        var v2 = v1 + cols;
        var v3 = v2 + cols;
        var first = t.First;
        var second = t.Second;
        var nibble = t.Nibble;
        var two = TBits.Two;
        var acc = Vector128<float>.Zero;
        for (var g = 0; g < groups; g++)
        {
            var s0 = Vector128<int>.Zero; var s1 = s0; var s2 = s0; var s3 = s0;
            var offset = g * groupBytes;
            var col = g * Cq.GroupSize;
            if (two)
            {
                for (var half = 0; half < 2; half++)
                {
                    var source = AdvSimd.LoadVector128(packed + offset + half * 16);
                    var lo = AdvSimd.And(source, nibble);
                    var hi = AdvSimd.ShiftRightLogical(source, 4);
                    var c = col + half * 16;
                    if (typeof(TDot) == typeof(WideningNeonDot))
                    {
                        ShortFour(Look(first, lo), Look(second, lo), v0 + c, v1 + c, v2 + c, v3 + c, ref s0, ref s1, ref s2, ref s3);
                        ShortFour(Look(first, hi), Look(second, hi), v0 + c + 64, v1 + c + 64, v2 + c + 64, v3 + c + 64, ref s0, ref s1, ref s2, ref s3);
                    }
                    else
                    {
                        Four<TDot>(Look(first, lo), v0 + c, v1 + c, v2 + c, v3 + c, ref s0, ref s1, ref s2, ref s3);
                        Four<TDot>(Look(second, lo), v0 + c + 32, v1 + c + 32, v2 + c + 32, v3 + c + 32, ref s0, ref s1, ref s2, ref s3);
                        Four<TDot>(Look(first, hi), v0 + c + 64, v1 + c + 64, v2 + c + 64, v3 + c + 64, ref s0, ref s1, ref s2, ref s3);
                        Four<TDot>(Look(second, hi), v0 + c + 96, v1 + c + 96, v2 + c + 96, v3 + c + 96, ref s0, ref s1, ref s2, ref s3);
                    }
                }
            }
            else
            {
                for (var q = 0; q < 4; q++)
                {
                    var source = AdvSimd.LoadVector128(packed + offset + q * 16);
                    var c = col + (q >> 1) * 64 + (q & 1) * 16;
                    if (typeof(TDot) == typeof(WideningNeonDot))
                    {
                        ShortFour(Look(first, AdvSimd.And(source, nibble)), Look(first, AdvSimd.ShiftRightLogical(source, 4)), v0 + c, v1 + c, v2 + c, v3 + c, ref s0, ref s1, ref s2, ref s3);
                    }
                    else
                    {
                        Four<TDot>(Look(first, AdvSimd.And(source, nibble)), v0 + c, v1 + c, v2 + c, v3 + c, ref s0, ref s1, ref s2, ref s3);
                        Four<TDot>(Look(first, AdvSimd.ShiftRightLogical(source, 4)), v0 + c + 32, v1 + c + 32, v2 + c + 32, v3 + c + 32, ref s0, ref s1, ref s2, ref s3);
                    }
                }
            }
            acc = AdvSimd.Add(acc, AdvSimd.Multiply(Totals<TDot>(s0, s1, s2, s3, biasQuads + g * 4), AdvSimd.LoadVector128(quads + g * 4)));
        }
        var result = AdvSimd.Subtract(acc, bias);
        y[0] = result.GetElement(0);
        y[ldy] = result.GetElement(1);
        y[2 * ldy] = result.GetElement(2);
        y[3 * ldy] = result.GetElement(3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Four<TDot>(Vector128<sbyte> weights, sbyte* x0, sbyte* x1, sbyte* x2, sbyte* x3,
        ref Vector128<int> s0, ref Vector128<int> s1, ref Vector128<int> s2, ref Vector128<int> s3)
        where TDot : struct, INeonDot
    {
        s0 = TDot.Dot(s0, weights, AdvSimd.LoadVector128(x0));
        s1 = TDot.Dot(s1, weights, AdvSimd.LoadVector128(x1));
        s2 = TDot.Dot(s2, weights, AdvSimd.LoadVector128(x2));
        s3 = TDot.Dot(s3, weights, AdvSimd.LoadVector128(x3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void ShortFour(Vector128<sbyte> first, Vector128<sbyte> second, sbyte* x0, sbyte* x1, sbyte* x2, sbyte* x3,
        ref Vector128<int> s0, ref Vector128<int> s1, ref Vector128<int> s2, ref Vector128<int> s3)
    {
        s0 = ShortAdd(s0, first, second, x0);
        s1 = ShortAdd(s1, first, second, x1);
        s2 = ShortAdd(s2, first, second, x2);
        s3 = ShortAdd(s3, first, second, x3);
    }
}
#endif

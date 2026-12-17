#if NEEDLE_SIMD
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Needle;

// Head count of a NEON attention value pass, as a type parameter so the unused accumulators compile away.
internal interface INeonHeads
{
    static abstract int Count { get; }
}

internal readonly struct NeonHeads1 : INeonHeads { public static int Count => 1; }
internal readonly struct NeonHeads2 : INeonHeads { public static int Count => 2; }
internal readonly struct NeonHeads3 : INeonHeads { public static int Count => 3; }
internal readonly struct NeonHeads4 : INeonHeads { public static int Count => 4; }
internal readonly struct NeonHeads5 : INeonHeads { public static int Count => 5; }
internal readonly struct NeonHeads6 : INeonHeads { public static int Count => 6; }

internal interface INeonScoreMode
{
    static abstract bool Short { get; }
}

internal readonly struct NeonShortScore : INeonScoreMode { public static bool Short => true; }
internal readonly struct NeonWideScore : INeonScoreMode { public static bool Short => false; }

[SkipLocalsInit]
internal static unsafe class NeonAttention
{
    const float InverseSqrtQkDim = 0.14433756729740643f;
    const int MaxHeads = 6;

    static readonly bool UseDotProduct = Dp.IsSupported && Environment.GetEnvironmentVariable("NEEDLE_NODP") == null;

    public static void Tile(in AttentionTile tile)
    {
        var count = tile.Count;
        if (UseDotProduct) Scores<SdotNeonDot>(tile);
        else Scores<WideningNeonDot>(tile);
        var valueScales = tile.ValueScales + (long)tile.First * tile.ScaleStride;
        for (var h = 0; h < tile.Heads; h++)
        {
            var probDst = tile.Probabilities != null ? tile.Probabilities + (long)h * tile.ProbabilityStride + tile.First : null;
            SoftmaxAndScale(tile.Scores + h * count, count, valueScales, tile.ScaleStride, probDst);
        }
        for (var first = 0; first < tile.Heads; first += MaxHeads)
        {
            switch (Math.Min(MaxHeads, tile.Heads - first))
            {
                case 1: Values1(tile, first); break;
                case 2: Values2(tile, first); break;
                case 3: Values3(tile, first); break;
                case 4: Values<NeonHeads4>(tile, first); break;
                case 5: Values<NeonHeads5>(tile, first); break;
                case 6: Values<NeonHeads6>(tile, first); break;
            }
        }
    }

    static void Scores<TDot>(in AttentionTile tile) where TDot : struct, INeonDot
    {
        var heads = tile.Heads;
        var qScales = stackalloc float[heads];
        for (var h = 0; h < heads; h++) qScales[h] = tile.QueryScales[h] * InverseSqrtQkDim;
        if (typeof(TDot) == typeof(SdotNeonDot))
        {
            ScoresCore<SdotNeonDot, NeonWideScore>(tile, qScales);
            return;
        }
        var minVec = Vector128.Create((sbyte)-128);
        var anyMin = Vector128<sbyte>.Zero;
        var qTotal = heads * 48;
        for (var i = 0; i < qTotal; i += 48)
        {
            anyMin = AdvSimd.Or(anyMin, AdvSimd.CompareEqual(AdvSimd.LoadVector128(tile.Queries + i), minVec));
            anyMin = AdvSimd.Or(anyMin, AdvSimd.CompareEqual(AdvSimd.LoadVector128(tile.Queries + i + 16), minVec));
            anyMin = AdvSimd.Or(anyMin, AdvSimd.CompareEqual(AdvSimd.LoadVector128(tile.Queries + i + 32), minVec));
        }
        if (AdvSimd.Arm64.MaxAcross(anyMin.AsByte()).ToScalar() == 0)
            ScoresCore<WideningNeonDot, NeonShortScore>(tile, qScales);
        else
            ScoresCore<WideningNeonDot, NeonWideScore>(tile, qScales);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<int> Dot48Short(
        Vector128<sbyte> q0, Vector128<sbyte> q1, Vector128<sbyte> q2,
        Vector128<sbyte> k0, Vector128<sbyte> k1, Vector128<sbyte> k2)
    {
        var p0 = AdvSimd.MultiplyWideningUpper(q0, k0);
        p0 = AdvSimd.MultiplyWideningLowerAndAdd(p0, q0.GetLower(), k0.GetLower());
        var acc = AdvSimd.AddPairwiseWidening(p0);
        var p1 = AdvSimd.MultiplyWideningUpper(q1, k1);
        p1 = AdvSimd.MultiplyWideningLowerAndAdd(p1, q1.GetLower(), k1.GetLower());
        acc = AdvSimd.AddPairwiseWideningAndAdd(acc, p1);
        var p2 = AdvSimd.MultiplyWideningUpper(q2, k2);
        p2 = AdvSimd.MultiplyWideningLowerAndAdd(p2, q2.GetLower(), k2.GetLower());
        return AdvSimd.AddPairwiseWideningAndAdd(acc, p2);
    }

    static void ScoresCore<TDot, TShort>(in AttentionTile tile, float* qScales)
        where TDot : struct, INeonDot
        where TShort : struct, INeonScoreMode
    {
        var count = tile.Count;
        var heads = tile.Heads;
        nint keyStride = tile.KeyStride;
        nint scaleStride = tile.ScaleStride;
        var keys = tile.Keys + (long)tile.First * keyStride;
        var keyScales = tile.KeyScales + (long)tile.First * scaleStride;
        var s = 0;
        for (; s + 4 <= count; s += 4)
        {
            var k0 = keys + s * keyStride;
            var k1 = k0 + keyStride;
            var k2 = k1 + keyStride;
            var k3 = k2 + keyStride;
            var k00 = AdvSimd.LoadVector128(k0);
            var k01 = AdvSimd.LoadVector128(k0 + 16);
            var k02 = AdvSimd.LoadVector128(k0 + 32);
            var k10 = AdvSimd.LoadVector128(k1);
            var k11 = AdvSimd.LoadVector128(k1 + 16);
            var k12 = AdvSimd.LoadVector128(k1 + 32);
            var k20 = AdvSimd.LoadVector128(k2);
            var k21 = AdvSimd.LoadVector128(k2 + 16);
            var k22 = AdvSimd.LoadVector128(k2 + 32);
            var k30 = AdvSimd.LoadVector128(k3);
            var k31 = AdvSimd.LoadVector128(k3 + 16);
            var k32 = AdvSimd.LoadVector128(k3 + 32);
            var scale = keyScales + s * scaleStride;
            var keyScale = Vector128.Create(scale[0], scale[scaleStride], scale[2 * scaleStride], scale[3 * scaleStride]);
            for (var h = 0; h < heads; h++)
            {
                var query = tile.Queries + h * 48;
                var q0 = AdvSimd.LoadVector128(query);
                var q1 = AdvSimd.LoadVector128(query + 16);
                var q2 = AdvSimd.LoadVector128(query + 32);
                Vector128<int> d0, d1, d2, d3;
                if (TShort.Short)
                {
                    d0 = Dot48Short(q0, q1, q2, k00, k01, k02);
                    d1 = Dot48Short(q0, q1, q2, k10, k11, k12);
                    d2 = Dot48Short(q0, q1, q2, k20, k21, k22);
                    d3 = Dot48Short(q0, q1, q2, k30, k31, k32);
                }
                else
                {
                    d0 = TDot.Dot(TDot.Dot(TDot.Dot(Vector128<int>.Zero, q0, k00), q1, k01), q2, k02);
                    d1 = TDot.Dot(TDot.Dot(TDot.Dot(Vector128<int>.Zero, q0, k10), q1, k11), q2, k12);
                    d2 = TDot.Dot(TDot.Dot(TDot.Dot(Vector128<int>.Zero, q0, k20), q1, k21), q2, k22);
                    d3 = TDot.Dot(TDot.Dot(TDot.Dot(Vector128<int>.Zero, q0, k30), q1, k31), q2, k32);
                }
                var dots = AdvSimd.ConvertToSingle(AdvSimd.Arm64.AddPairwise(AdvSimd.Arm64.AddPairwise(d0, d1), AdvSimd.Arm64.AddPairwise(d2, d3)));
                var queryScale = Vector128.Create(qScales[h]);
                AdvSimd.Store(tile.Scores + h * count + s, AdvSimd.Multiply(AdvSimd.Multiply(dots, keyScale), queryScale));
            }
        }
        for (; s < count; s++)
        {
            var key = keys + s * keyStride;
            var k0 = AdvSimd.LoadVector128(key);
            var k1 = AdvSimd.LoadVector128(key + 16);
            var k2 = AdvSimd.LoadVector128(key + 32);
            var keyScale = keyScales[s * scaleStride];
            for (var h = 0; h < heads; h++)
            {
                var query = tile.Queries + h * 48;
                var q0 = AdvSimd.LoadVector128(query);
                var q1 = AdvSimd.LoadVector128(query + 16);
                var q2 = AdvSimd.LoadVector128(query + 32);
                var d = TShort.Short
                    ? Dot48Short(q0, q1, q2, k0, k1, k2)
                    : TDot.Dot(TDot.Dot(TDot.Dot(Vector128<int>.Zero, q0, k0), q1, k1), q2, k2);
                tile.Scores[h * count + s] = AdvSimd.Arm64.AddAcross(d).ToScalar() * keyScale * qScales[h];
            }
        }
    }

    static void SoftmaxAndScale(float* scores, int count, float* valueScales, int stride, float* probabilities)
    {
        nint scaleStride = stride;
        var peak = Neon.Peak(scores, count);
        var shift = Vector128.Create(peak);
        var sum = Vector128<float>.Zero;
        var vectorEnd = count & ~3;
        var i = 0;
        for (; i < vectorEnd; i += 4)
        {
            var e = Neon.Exp(AdvSimd.Subtract(AdvSimd.LoadVector128(scores + i), shift));
            AdvSimd.Store(scores + i, e);
            sum = AdvSimd.Add(sum, e);
        }
        var total = Neon.HorizontalSum(sum);
        for (; i < count; i++)
        {
            scores[i] = MathF.Exp(scores[i] - peak);
            total += scores[i];
        }
        var inverse = Vector128.Create(1f / total);
        for (i = 0; i < vectorEnd; i += 4)
        {
            var p = AdvSimd.Multiply(AdvSimd.LoadVector128(scores + i), inverse);
            if (probabilities != null) AdvSimd.Store(probabilities + i, p);
            var vs = valueScales + i * scaleStride;
            var vScale = Vector128.Create(vs[0], vs[scaleStride], vs[2 * scaleStride], vs[3 * scaleStride]);
            AdvSimd.Store(scores + i, AdvSimd.Multiply(p, vScale));
        }
        for (; i < count; i++)
        {
            var p = scores[i] / total;
            if (probabilities != null) probabilities[i] = p;
            scores[i] = p * valueScales[i * scaleStride];
        }
    }

    static void Values1(in AttentionTile tile, int firstHead)
    {
        var count = tile.Count;
        nint valueStride = tile.ValueStride;
        var values = tile.Values + (long)tile.First * valueStride;
        var weights = tile.Scores + firstHead * count;
        var a0 = Vector128<float>.Zero;
        var b0 = a0;
        var c0 = a0;
        var d0 = a0;
        var a1 = a0;
        var b1 = a0;
        var c1 = a0;
        var d1 = a0;
        var a2 = a0;
        var b2 = a0;
        var c2 = a0;
        var d2 = a0;
        var a3 = a0;
        var b3 = a0;
        var c3 = a0;
        var d3 = a0;
        var row = values;
        var s = 0;
        for (; s + 4 <= count; s += 4)
        {
            var w = AdvSimd.LoadVector128(weights + s);
            Values1Step(row, w, 0, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2, ref a3, ref b3, ref c3, ref d3);
            row += valueStride;
            Values1Step(row, w, 1, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2, ref a3, ref b3, ref c3, ref d3);
            row += valueStride;
            Values1Step(row, w, 2, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2, ref a3, ref b3, ref c3, ref d3);
            row += valueStride;
            Values1Step(row, w, 3, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2, ref a3, ref b3, ref c3, ref d3);
            row += valueStride;
        }
        for (; s < count; s++)
        {
            var w = Vector128.Create(weights[s]);
            var v0 = AdvSimd.LoadVector128(row);
            var w00 = AdvSimd.SignExtendWideningLower(v0.GetLower());
            var w01 = AdvSimd.SignExtendWideningUpper(v0);
            a0 = AdvSimd.FusedMultiplyAdd(a0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w00.GetLower())), w);
            b0 = AdvSimd.FusedMultiplyAdd(b0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w00)), w);
            c0 = AdvSimd.FusedMultiplyAdd(c0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w01.GetLower())), w);
            d0 = AdvSimd.FusedMultiplyAdd(d0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w01)), w);
            var v1 = AdvSimd.LoadVector128(row + 16);
            var w10 = AdvSimd.SignExtendWideningLower(v1.GetLower());
            var w11 = AdvSimd.SignExtendWideningUpper(v1);
            a1 = AdvSimd.FusedMultiplyAdd(a1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w10.GetLower())), w);
            b1 = AdvSimd.FusedMultiplyAdd(b1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w10)), w);
            c1 = AdvSimd.FusedMultiplyAdd(c1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w11.GetLower())), w);
            d1 = AdvSimd.FusedMultiplyAdd(d1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w11)), w);
            var v2 = AdvSimd.LoadVector128(row + 32);
            var w20 = AdvSimd.SignExtendWideningLower(v2.GetLower());
            var w21 = AdvSimd.SignExtendWideningUpper(v2);
            a2 = AdvSimd.FusedMultiplyAdd(a2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w20.GetLower())), w);
            b2 = AdvSimd.FusedMultiplyAdd(b2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w20)), w);
            c2 = AdvSimd.FusedMultiplyAdd(c2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w21.GetLower())), w);
            d2 = AdvSimd.FusedMultiplyAdd(d2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w21)), w);
            var v3 = AdvSimd.LoadVector128(row + 48);
            var w30 = AdvSimd.SignExtendWideningLower(v3.GetLower());
            var w31 = AdvSimd.SignExtendWideningUpper(v3);
            a3 = AdvSimd.FusedMultiplyAdd(a3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w30.GetLower())), w);
            b3 = AdvSimd.FusedMultiplyAdd(b3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w30)), w);
            c3 = AdvSimd.FusedMultiplyAdd(c3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w31.GetLower())), w);
            d3 = AdvSimd.FusedMultiplyAdd(d3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w31)), w);
            row += valueStride;
        }
        var output = tile.Output + firstHead * 64;
        AdvSimd.Store(output, a0);
        AdvSimd.Store(output + 4, b0);
        AdvSimd.Store(output + 8, c0);
        AdvSimd.Store(output + 12, d0);
        AdvSimd.Store(output + 16, a1);
        AdvSimd.Store(output + 20, b1);
        AdvSimd.Store(output + 24, c1);
        AdvSimd.Store(output + 28, d1);
        AdvSimd.Store(output + 32, a2);
        AdvSimd.Store(output + 36, b2);
        AdvSimd.Store(output + 40, c2);
        AdvSimd.Store(output + 44, d2);
        AdvSimd.Store(output + 48, a3);
        AdvSimd.Store(output + 52, b3);
        AdvSimd.Store(output + 56, c3);
        AdvSimd.Store(output + 60, d3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<float> FmaSelected(Vector128<float> a, Vector128<float> b, Vector128<float> w, byte lane) => lane switch
    {
        0 => AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a, b, w, 0),
        1 => AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a, b, w, 1),
        2 => AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a, b, w, 2),
        _ => AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a, b, w, 3),
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Values1Step(sbyte* row, Vector128<float> w, byte lane,
        ref Vector128<float> a0, ref Vector128<float> b0, ref Vector128<float> c0, ref Vector128<float> d0,
        ref Vector128<float> a1, ref Vector128<float> b1, ref Vector128<float> c1, ref Vector128<float> d1,
        ref Vector128<float> a2, ref Vector128<float> b2, ref Vector128<float> c2, ref Vector128<float> d2,
        ref Vector128<float> a3, ref Vector128<float> b3, ref Vector128<float> c3, ref Vector128<float> d3)
    {
        var v0 = AdvSimd.LoadVector128(row);
        var w00 = AdvSimd.SignExtendWideningLower(v0.GetLower());
        var w01 = AdvSimd.SignExtendWideningUpper(v0);
        a0 = FmaSelected(a0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w00.GetLower())), w, lane);
        b0 = FmaSelected(b0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w00)), w, lane);
        c0 = FmaSelected(c0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w01.GetLower())), w, lane);
        d0 = FmaSelected(d0, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w01)), w, lane);
        var v1 = AdvSimd.LoadVector128(row + 16);
        var w10 = AdvSimd.SignExtendWideningLower(v1.GetLower());
        var w11 = AdvSimd.SignExtendWideningUpper(v1);
        a1 = FmaSelected(a1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w10.GetLower())), w, lane);
        b1 = FmaSelected(b1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w10)), w, lane);
        c1 = FmaSelected(c1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w11.GetLower())), w, lane);
        d1 = FmaSelected(d1, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w11)), w, lane);
        var v2 = AdvSimd.LoadVector128(row + 32);
        var w20 = AdvSimd.SignExtendWideningLower(v2.GetLower());
        var w21 = AdvSimd.SignExtendWideningUpper(v2);
        a2 = FmaSelected(a2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w20.GetLower())), w, lane);
        b2 = FmaSelected(b2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w20)), w, lane);
        c2 = FmaSelected(c2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w21.GetLower())), w, lane);
        d2 = FmaSelected(d2, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w21)), w, lane);
        var v3 = AdvSimd.LoadVector128(row + 48);
        var w30 = AdvSimd.SignExtendWideningLower(v3.GetLower());
        var w31 = AdvSimd.SignExtendWideningUpper(v3);
        a3 = FmaSelected(a3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w30.GetLower())), w, lane);
        b3 = FmaSelected(b3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w30)), w, lane);
        c3 = FmaSelected(c3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(w31.GetLower())), w, lane);
        d3 = FmaSelected(d3, AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(w31)), w, lane);
    }

    static void Values2(in AttentionTile tile, int firstHead)
    {
        var count = tile.Count;
        nint valueStride = tile.ValueStride;
        var values = tile.Values + (long)tile.First * valueStride;
        var p0 = tile.Scores + firstHead * count;
        var p1 = p0 + count;
        for (var column = 0; column < 64; column += 32)
        {
            var a0 = Vector128<float>.Zero;
            var b0 = a0;
            var c0 = a0;
            var d0 = a0;
            var e0 = a0;
            var f0 = a0;
            var g0 = a0;
            var h0 = a0;
            var a1 = a0;
            var b1 = a0;
            var c1 = a0;
            var d1 = a0;
            var e1 = a0;
            var f1 = a0;
            var g1 = a0;
            var h1 = a0;
            var row = values + column;
            var s = 0;
            for (; s + 4 <= count; s += 4)
            {
                var w0 = AdvSimd.LoadVector128(p0 + s);
                var w1 = AdvSimd.LoadVector128(p1 + s);
                Values2Step(row, w0, w1, 0, ref a0, ref b0, ref c0, ref d0, ref e0, ref f0, ref g0, ref h0, ref a1, ref b1, ref c1, ref d1, ref e1, ref f1, ref g1, ref h1);
                row += valueStride;
                Values2Step(row, w0, w1, 1, ref a0, ref b0, ref c0, ref d0, ref e0, ref f0, ref g0, ref h0, ref a1, ref b1, ref c1, ref d1, ref e1, ref f1, ref g1, ref h1);
                row += valueStride;
                Values2Step(row, w0, w1, 2, ref a0, ref b0, ref c0, ref d0, ref e0, ref f0, ref g0, ref h0, ref a1, ref b1, ref c1, ref d1, ref e1, ref f1, ref g1, ref h1);
                row += valueStride;
                Values2Step(row, w0, w1, 3, ref a0, ref b0, ref c0, ref d0, ref e0, ref f0, ref g0, ref h0, ref a1, ref b1, ref c1, ref d1, ref e1, ref f1, ref g1, ref h1);
                row += valueStride;
            }
            for (; s < count; s++)
            {
                var w0 = Vector128.Create(p0[s]);
                var w1 = Vector128.Create(p1[s]);
                var v0 = AdvSimd.LoadVector128(row);
                var x00 = AdvSimd.SignExtendWideningLower(v0.GetLower());
                var x01 = AdvSimd.SignExtendWideningUpper(v0);
                var s0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x00.GetLower()));
                var s1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x00));
                var s2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x01.GetLower()));
                var s3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x01));
                a0 = AdvSimd.FusedMultiplyAdd(a0, s0, w0);
                b0 = AdvSimd.FusedMultiplyAdd(b0, s1, w0);
                c0 = AdvSimd.FusedMultiplyAdd(c0, s2, w0);
                d0 = AdvSimd.FusedMultiplyAdd(d0, s3, w0);
                a1 = AdvSimd.FusedMultiplyAdd(a1, s0, w1);
                b1 = AdvSimd.FusedMultiplyAdd(b1, s1, w1);
                c1 = AdvSimd.FusedMultiplyAdd(c1, s2, w1);
                d1 = AdvSimd.FusedMultiplyAdd(d1, s3, w1);
                var v1 = AdvSimd.LoadVector128(row + 16);
                var x10 = AdvSimd.SignExtendWideningLower(v1.GetLower());
                var x11 = AdvSimd.SignExtendWideningUpper(v1);
                s0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x10.GetLower()));
                s1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x10));
                s2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x11.GetLower()));
                s3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x11));
                e0 = AdvSimd.FusedMultiplyAdd(e0, s0, w0);
                f0 = AdvSimd.FusedMultiplyAdd(f0, s1, w0);
                g0 = AdvSimd.FusedMultiplyAdd(g0, s2, w0);
                h0 = AdvSimd.FusedMultiplyAdd(h0, s3, w0);
                e1 = AdvSimd.FusedMultiplyAdd(e1, s0, w1);
                f1 = AdvSimd.FusedMultiplyAdd(f1, s1, w1);
                g1 = AdvSimd.FusedMultiplyAdd(g1, s2, w1);
                h1 = AdvSimd.FusedMultiplyAdd(h1, s3, w1);
                row += valueStride;
            }
            var output = tile.Output + firstHead * 64 + column;
            AdvSimd.Store(output, a0);
            AdvSimd.Store(output + 4, b0);
            AdvSimd.Store(output + 8, c0);
            AdvSimd.Store(output + 12, d0);
            AdvSimd.Store(output + 16, e0);
            AdvSimd.Store(output + 20, f0);
            AdvSimd.Store(output + 24, g0);
            AdvSimd.Store(output + 28, h0);
            AdvSimd.Store(output + 64, a1);
            AdvSimd.Store(output + 68, b1);
            AdvSimd.Store(output + 72, c1);
            AdvSimd.Store(output + 76, d1);
            AdvSimd.Store(output + 80, e1);
            AdvSimd.Store(output + 84, f1);
            AdvSimd.Store(output + 88, g1);
            AdvSimd.Store(output + 92, h1);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Values2Step(sbyte* row, Vector128<float> w0, Vector128<float> w1, byte lane,
        ref Vector128<float> a0, ref Vector128<float> b0, ref Vector128<float> c0, ref Vector128<float> d0,
        ref Vector128<float> e0, ref Vector128<float> f0, ref Vector128<float> g0, ref Vector128<float> h0,
        ref Vector128<float> a1, ref Vector128<float> b1, ref Vector128<float> c1, ref Vector128<float> d1,
        ref Vector128<float> e1, ref Vector128<float> f1, ref Vector128<float> g1, ref Vector128<float> h1)
    {
        var v0 = AdvSimd.LoadVector128(row);
        var x00 = AdvSimd.SignExtendWideningLower(v0.GetLower());
        var x01 = AdvSimd.SignExtendWideningUpper(v0);
        var s0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x00.GetLower()));
        var s1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x00));
        var s2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x01.GetLower()));
        var s3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x01));
        a0 = FmaSelected(a0, s0, w0, lane);
        b0 = FmaSelected(b0, s1, w0, lane);
        c0 = FmaSelected(c0, s2, w0, lane);
        d0 = FmaSelected(d0, s3, w0, lane);
        a1 = FmaSelected(a1, s0, w1, lane);
        b1 = FmaSelected(b1, s1, w1, lane);
        c1 = FmaSelected(c1, s2, w1, lane);
        d1 = FmaSelected(d1, s3, w1, lane);
        var v1 = AdvSimd.LoadVector128(row + 16);
        var x10 = AdvSimd.SignExtendWideningLower(v1.GetLower());
        var x11 = AdvSimd.SignExtendWideningUpper(v1);
        s0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x10.GetLower()));
        s1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x10));
        s2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x11.GetLower()));
        s3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x11));
        e0 = FmaSelected(e0, s0, w0, lane);
        f0 = FmaSelected(f0, s1, w0, lane);
        g0 = FmaSelected(g0, s2, w0, lane);
        h0 = FmaSelected(h0, s3, w0, lane);
        e1 = FmaSelected(e1, s0, w1, lane);
        f1 = FmaSelected(f1, s1, w1, lane);
        g1 = FmaSelected(g1, s2, w1, lane);
        h1 = FmaSelected(h1, s3, w1, lane);
    }

    static void Values3(in AttentionTile tile, int firstHead)
    {
        var count = tile.Count;
        nint valueStride = tile.ValueStride;
        var values = tile.Values + (long)tile.First * valueStride;
        var p0 = tile.Scores + firstHead * count;
        var p1 = p0 + count;
        var p2 = p1 + count;
        for (var column = 0; column < 64; column += 16)
        {
            var a0 = Vector128<float>.Zero;
            var b0 = a0;
            var c0 = a0;
            var d0 = a0;
            var a1 = a0;
            var b1 = a0;
            var c1 = a0;
            var d1 = a0;
            var a2 = a0;
            var b2 = a0;
            var c2 = a0;
            var d2 = a0;
            var row = values + column;
            var s = 0;
            for (; s + 4 <= count; s += 4)
            {
                var w0 = AdvSimd.LoadVector128(p0 + s);
                var w1 = AdvSimd.LoadVector128(p1 + s);
                var w2 = AdvSimd.LoadVector128(p2 + s);
                Values3Step(row, w0, w1, w2, 0, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2);
                row += valueStride;
                Values3Step(row, w0, w1, w2, 1, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2);
                row += valueStride;
                Values3Step(row, w0, w1, w2, 2, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2);
                row += valueStride;
                Values3Step(row, w0, w1, w2, 3, ref a0, ref b0, ref c0, ref d0, ref a1, ref b1, ref c1, ref d1, ref a2, ref b2, ref c2, ref d2);
                row += valueStride;
            }
            for (; s < count; s++)
            {
                var v = AdvSimd.LoadVector128(row);
                var x0 = AdvSimd.SignExtendWideningLower(v.GetLower());
                var x1 = AdvSimd.SignExtendWideningUpper(v);
                var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x0.GetLower()));
                var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x0));
                var f2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x1.GetLower()));
                var f3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x1));
                var w0 = Vector128.Create(p0[s]);
                var w1 = Vector128.Create(p1[s]);
                var w2 = Vector128.Create(p2[s]);
                a0 = AdvSimd.FusedMultiplyAdd(a0, w0, f0);
                b0 = AdvSimd.FusedMultiplyAdd(b0, w0, f1);
                c0 = AdvSimd.FusedMultiplyAdd(c0, w0, f2);
                d0 = AdvSimd.FusedMultiplyAdd(d0, w0, f3);
                a1 = AdvSimd.FusedMultiplyAdd(a1, w1, f0);
                b1 = AdvSimd.FusedMultiplyAdd(b1, w1, f1);
                c1 = AdvSimd.FusedMultiplyAdd(c1, w1, f2);
                d1 = AdvSimd.FusedMultiplyAdd(d1, w1, f3);
                a2 = AdvSimd.FusedMultiplyAdd(a2, w2, f0);
                b2 = AdvSimd.FusedMultiplyAdd(b2, w2, f1);
                c2 = AdvSimd.FusedMultiplyAdd(c2, w2, f2);
                d2 = AdvSimd.FusedMultiplyAdd(d2, w2, f3);
                row += valueStride;
            }
            var output = tile.Output + firstHead * 64 + column;
            AdvSimd.Store(output, a0);
            AdvSimd.Store(output + 4, b0);
            AdvSimd.Store(output + 8, c0);
            AdvSimd.Store(output + 12, d0);
            AdvSimd.Store(output + 64, a1);
            AdvSimd.Store(output + 68, b1);
            AdvSimd.Store(output + 72, c1);
            AdvSimd.Store(output + 76, d1);
            AdvSimd.Store(output + 128, a2);
            AdvSimd.Store(output + 132, b2);
            AdvSimd.Store(output + 136, c2);
            AdvSimd.Store(output + 140, d2);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void Values3Step(sbyte* row, Vector128<float> w0, Vector128<float> w1, Vector128<float> w2, byte lane,
        ref Vector128<float> a0, ref Vector128<float> b0, ref Vector128<float> c0, ref Vector128<float> d0,
        ref Vector128<float> a1, ref Vector128<float> b1, ref Vector128<float> c1, ref Vector128<float> d1,
        ref Vector128<float> a2, ref Vector128<float> b2, ref Vector128<float> c2, ref Vector128<float> d2)
    {
        var v = AdvSimd.LoadVector128(row);
        var x0 = AdvSimd.SignExtendWideningLower(v.GetLower());
        var x1 = AdvSimd.SignExtendWideningUpper(v);
        var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x0.GetLower()));
        var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x0));
        a0 = FmaSelected(a0, f0, w0, lane);
        b0 = FmaSelected(b0, f1, w0, lane);
        a1 = FmaSelected(a1, f0, w1, lane);
        b1 = FmaSelected(b1, f1, w1, lane);
        a2 = FmaSelected(a2, f0, w2, lane);
        b2 = FmaSelected(b2, f1, w2, lane);
        var f2 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(x1.GetLower()));
        var f3 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(x1));
        c0 = FmaSelected(c0, f2, w0, lane);
        d0 = FmaSelected(d0, f3, w0, lane);
        c1 = FmaSelected(c1, f2, w1, lane);
        d1 = FmaSelected(d1, f3, w1, lane);
        c2 = FmaSelected(c2, f2, w2, lane);
        d2 = FmaSelected(d2, f3, w2, lane);
    }

    static void Values<THeads>(in AttentionTile tile, int firstHead) where THeads : struct, INeonHeads
    {
        var count = tile.Count;
        nint valueStride = tile.ValueStride;
        var values = tile.Values + tile.First * valueStride;
        var weights = tile.Scores + firstHead * count;
        var p0 = weights;
        var p1 = weights + 1 * count;
        var p2 = weights + 2 * count;
        var p3 = weights + 3 * count;
        var p4 = weights + 4 * count;
        var p5 = weights + 5 * count;
        for (var column = 0; column < 64; column += 8)
        {
            var a0 = Vector128<float>.Zero;
            var b0 = Vector128<float>.Zero;
            var a1 = Vector128<float>.Zero;
            var b1 = Vector128<float>.Zero;
            var a2 = Vector128<float>.Zero;
            var b2 = Vector128<float>.Zero;
            var a3 = Vector128<float>.Zero;
            var b3 = Vector128<float>.Zero;
            var a4 = Vector128<float>.Zero;
            var b4 = Vector128<float>.Zero;
            var a5 = Vector128<float>.Zero;
            var b5 = Vector128<float>.Zero;
            var row = values + column;
            var s = 0;
            for (; s + 4 <= count; s += 4)
            {
                var w0 = AdvSimd.LoadVector128(p0 + s);
                var w1 = THeads.Count > 1 ? AdvSimd.LoadVector128(p1 + s) : default;
                var w2 = THeads.Count > 2 ? AdvSimd.LoadVector128(p2 + s) : default;
                var w3 = THeads.Count > 3 ? AdvSimd.LoadVector128(p3 + s) : default;
                var w4 = THeads.Count > 4 ? AdvSimd.LoadVector128(p4 + s) : default;
                var w5 = THeads.Count > 5 ? AdvSimd.LoadVector128(p5 + s) : default;
                {
                    var wide = AdvSimd.SignExtendWideningLower(AdvSimd.LoadVector64(row));
                    var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(wide.GetLower()));
                    var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(wide));
                    a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, f0, w0, 0);
                    b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, f1, w0, 0);
                    if (THeads.Count > 1)
                    {
                        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, f0, w1, 0);
                        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, f1, w1, 0);
                    }
                    if (THeads.Count > 2)
                    {
                        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, f0, w2, 0);
                        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, f1, w2, 0);
                    }
                    if (THeads.Count > 3)
                    {
                        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, f0, w3, 0);
                        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, f1, w3, 0);
                    }
                    if (THeads.Count > 4)
                    {
                        a4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a4, f0, w4, 0);
                        b4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b4, f1, w4, 0);
                    }
                    if (THeads.Count > 5)
                    {
                        a5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a5, f0, w5, 0);
                        b5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b5, f1, w5, 0);
                    }
                    row += valueStride;
                }
                {
                    var wide = AdvSimd.SignExtendWideningLower(AdvSimd.LoadVector64(row));
                    var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(wide.GetLower()));
                    var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(wide));
                    a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, f0, w0, 1);
                    b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, f1, w0, 1);
                    if (THeads.Count > 1)
                    {
                        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, f0, w1, 1);
                        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, f1, w1, 1);
                    }
                    if (THeads.Count > 2)
                    {
                        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, f0, w2, 1);
                        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, f1, w2, 1);
                    }
                    if (THeads.Count > 3)
                    {
                        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, f0, w3, 1);
                        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, f1, w3, 1);
                    }
                    if (THeads.Count > 4)
                    {
                        a4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a4, f0, w4, 1);
                        b4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b4, f1, w4, 1);
                    }
                    if (THeads.Count > 5)
                    {
                        a5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a5, f0, w5, 1);
                        b5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b5, f1, w5, 1);
                    }
                    row += valueStride;
                }
                {
                    var wide = AdvSimd.SignExtendWideningLower(AdvSimd.LoadVector64(row));
                    var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(wide.GetLower()));
                    var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(wide));
                    a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, f0, w0, 2);
                    b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, f1, w0, 2);
                    if (THeads.Count > 1)
                    {
                        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, f0, w1, 2);
                        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, f1, w1, 2);
                    }
                    if (THeads.Count > 2)
                    {
                        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, f0, w2, 2);
                        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, f1, w2, 2);
                    }
                    if (THeads.Count > 3)
                    {
                        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, f0, w3, 2);
                        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, f1, w3, 2);
                    }
                    if (THeads.Count > 4)
                    {
                        a4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a4, f0, w4, 2);
                        b4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b4, f1, w4, 2);
                    }
                    if (THeads.Count > 5)
                    {
                        a5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a5, f0, w5, 2);
                        b5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b5, f1, w5, 2);
                    }
                    row += valueStride;
                }
                {
                    var wide = AdvSimd.SignExtendWideningLower(AdvSimd.LoadVector64(row));
                    var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(wide.GetLower()));
                    var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(wide));
                    a0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a0, f0, w0, 3);
                    b0 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b0, f1, w0, 3);
                    if (THeads.Count > 1)
                    {
                        a1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a1, f0, w1, 3);
                        b1 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b1, f1, w1, 3);
                    }
                    if (THeads.Count > 2)
                    {
                        a2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a2, f0, w2, 3);
                        b2 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b2, f1, w2, 3);
                    }
                    if (THeads.Count > 3)
                    {
                        a3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a3, f0, w3, 3);
                        b3 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b3, f1, w3, 3);
                    }
                    if (THeads.Count > 4)
                    {
                        a4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a4, f0, w4, 3);
                        b4 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b4, f1, w4, 3);
                    }
                    if (THeads.Count > 5)
                    {
                        a5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(a5, f0, w5, 3);
                        b5 = AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(b5, f1, w5, 3);
                    }
                    row += valueStride;
                }
            }
            for (; s < count; s++)
            {
                var wide = AdvSimd.SignExtendWideningLower(AdvSimd.LoadVector64(row));
                var f0 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningLower(wide.GetLower()));
                var f1 = AdvSimd.ConvertToSingle(AdvSimd.SignExtendWideningUpper(wide));
                var v0 = Vector128.Create(p0[s]);
                a0 = AdvSimd.FusedMultiplyAdd(a0, v0, f0);
                b0 = AdvSimd.FusedMultiplyAdd(b0, v0, f1);
                if (THeads.Count > 1)
                {
                    var v1 = Vector128.Create(p1[s]);
                    a1 = AdvSimd.FusedMultiplyAdd(a1, v1, f0);
                    b1 = AdvSimd.FusedMultiplyAdd(b1, v1, f1);
                }
                if (THeads.Count > 2)
                {
                    var v2 = Vector128.Create(p2[s]);
                    a2 = AdvSimd.FusedMultiplyAdd(a2, v2, f0);
                    b2 = AdvSimd.FusedMultiplyAdd(b2, v2, f1);
                }
                if (THeads.Count > 3)
                {
                    var v3 = Vector128.Create(p3[s]);
                    a3 = AdvSimd.FusedMultiplyAdd(a3, v3, f0);
                    b3 = AdvSimd.FusedMultiplyAdd(b3, v3, f1);
                }
                if (THeads.Count > 4)
                {
                    var v4 = Vector128.Create(p4[s]);
                    a4 = AdvSimd.FusedMultiplyAdd(a4, v4, f0);
                    b4 = AdvSimd.FusedMultiplyAdd(b4, v4, f1);
                }
                if (THeads.Count > 5)
                {
                    var v5 = Vector128.Create(p5[s]);
                    a5 = AdvSimd.FusedMultiplyAdd(a5, v5, f0);
                    b5 = AdvSimd.FusedMultiplyAdd(b5, v5, f1);
                }
                row += valueStride;
            }
            var output = tile.Output + firstHead * 64 + column;
            AdvSimd.Store(output, a0);
            AdvSimd.Store(output + 4, b0);
            if (THeads.Count > 1)
            {
                AdvSimd.Store(output + 64, a1);
                AdvSimd.Store(output + 68, b1);
            }
            if (THeads.Count > 2)
            {
                AdvSimd.Store(output + 128, a2);
                AdvSimd.Store(output + 132, b2);
            }
            if (THeads.Count > 3)
            {
                AdvSimd.Store(output + 192, a3);
                AdvSimd.Store(output + 196, b3);
            }
            if (THeads.Count > 4)
            {
                AdvSimd.Store(output + 256, a4);
                AdvSimd.Store(output + 260, b4);
            }
            if (THeads.Count > 5)
            {
                AdvSimd.Store(output + 320, a5);
                AdvSimd.Store(output + 324, b5);
            }
        }
    }
}
#endif

using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed unsafe class KernelTests
{
#if NEEDLE_SOURCE_HOST
    [Fact]
    public void PackageKernelsKeepTheIntrinsicTableAndRunTeamsDirectly()
    {
        Assert.True(Kernels.TryInstallSidecar(), NeedleRuntime.Describe());
        Assert.Equal("net10-unmanaged", Kernels.Provider);
        Assert.NotEqual(0, Kernels.Active.Softmax);
        Assert.NotEqual(0, Kernels.Active.MatMulRows);
        Assert.True(Kernels.Dispatch.IsEmpty);
        Assert.Equal(0, Kernels.SidecarDecodeTeam);
        Assert.Equal(0, Kernels.SidecarPrefillTeam);
    }
#endif

    [Fact]
    public void HadamardIsOrthonormalAndSelfInverse()
    {
        var x = stackalloc float[128];
        var original = stackalloc float[128];
        var random = new Random(7);
        for (var i = 0; i < 128; i++) original[i] = x[i] = (float)random.NextDouble() - 0.5f;
        Quant.Hadamard(x);
        double before = 0, after = 0;
        for (var i = 0; i < 128; i++) { before += original[i] * original[i]; after += x[i] * x[i]; }
        Assert.Equal(before, after, 4);
        Quant.Hadamard(x);
        for (var i = 0; i < 128; i++) Assert.Equal(original[i], x[i], 5);
    }

    [Fact]
    public void FakeA8SnapsToTheInt8Grid()
    {
        var x = stackalloc float[16];
        for (var i = 0; i < 16; i++) x[i] = (i - 8) * 0.37f;
        var scale = Quant.FakeA8(x, 16);
        for (var i = 0; i < 16; i++) Assert.Equal(Math.Round(x[i] / scale), x[i] / scale, 4);
        Assert.Equal(127, Math.Round(Math.Abs(x[0]) / scale));
    }

    [Fact]
    public void ExpMatchesLibmWithinSingleRounding()
    {
        if (!Simd.UseAvx) return;
        var input = stackalloc float[8];
        for (var i = 0; i < 8; i++) input[i] = -9f + 2.7f * i;
        var exp = Ops.Exp(System.Runtime.Intrinsics.X86.Avx.LoadVector256(input));
        for (var i = 0; i < 8; i++) Assert.InRange(exp[i] / MathF.Exp(input[i]), 1 - 2e-6, 1 + 2e-6);
    }
}

public sealed class BackendTests
{
    [Fact]
    public void ScalarBackendIsActiveWhenRequested()
    {
        var requested = Environment.GetEnvironmentVariable("NEEDLE_SCALAR") != null
            || string.Equals(Environment.GetEnvironmentVariable("NEEDLE_TIER"), "scalar", StringComparison.OrdinalIgnoreCase);
        Assert.Equal(!requested, Simd.Enabled || !System.Runtime.Intrinsics.X86.Avx2.IsSupported);
    }
}

public sealed class TierSelectionTests
{
    [Fact]
    public void ActiveTierMatchesHardware()
    {
        var forcedScalar = Environment.GetEnvironmentVariable("NEEDLE_SCALAR") != null
            || string.Equals(Environment.GetEnvironmentVariable("NEEDLE_TIER"), "scalar", StringComparison.OrdinalIgnoreCase);
        if (forcedScalar) Assert.Equal(CpuTier.Scalar, Tiers.Active);
        else if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported && !System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported)
            Assert.Equal(CpuTier.Scalar, Tiers.Active);
        else Assert.NotEqual(CpuTier.Scalar, Tiers.Active);
    }

    [Fact]
    public void ActiveTierIsExecutable()
    {
        switch (Tiers.Active)
        {
            case CpuTier.Scalar: break;
            case CpuTier.Avx2: Assert.True(System.Runtime.Intrinsics.X86.Avx2.IsSupported); break;
            case CpuTier.AvxVnni: Assert.True(System.Runtime.Intrinsics.X86.AvxVnni.IsSupported); break;
            case CpuTier.AvxVnniInt8: Assert.True(System.Runtime.Intrinsics.X86.AvxVnniInt8.IsSupported); break;
            case CpuTier.Avx512Bw:
                Assert.True(System.Runtime.Intrinsics.X86.Avx512F.IsSupported);
                Assert.True(System.Runtime.Intrinsics.X86.Avx512BW.IsSupported);
                break;
            case CpuTier.Avx512Vnni:
                Assert.True(EvexVnni.CpuHasAvx512Vnni);
                Assert.True(EvexVnni.Ready);
                break;
            case CpuTier.Neon:
            case CpuTier.NeonDot: Assert.True(System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported); break;
            default: Assert.Fail("Unknown tier."); break;
        }
    }
}

public sealed unsafe class AttentionTileTests
{
    const int Positions = 45;
    const int Avx2GuardBits = 0x7FC0A2A2;
    const int VnniGuardBits = 0x7FC0B3B3;

    readonly ITestOutputHelper output;

    public AttentionTileTests(ITestOutputHelper output) => this.output = output;

    [Theory]
    [InlineData(2, 6, 0, 45, false)]
    [InlineData(2, 6, 0, 45, true)]
    [InlineData(2, 6, 13, 32, true)]
    [InlineData(2, 6, 41, 4, true)]
    [InlineData(2, 3, 5, 40, false)]
    [InlineData(2, 5, 0, 45, true)]
    [InlineData(2, 2, 0, 17, false)]
    [InlineData(8, 1, 0, 45, true)]
    [InlineData(8, 1, 20, 25, false)]
    [InlineData(1, 6, 0, 1, true)]
    [InlineData(2, 6, 7, 2, false)]
    public void TileMatchesScalarReference(int kvHeads, int heads, int first, int count, bool capture)
    {
        var random = new Random(kvHeads * 1000 + heads * 100 + first + count);
        var queries = stackalloc sbyte[heads * 48];
        var queryScales = stackalloc float[heads];
        var keys = stackalloc sbyte[Positions * kvHeads * 48];
        var values = stackalloc sbyte[Positions * kvHeads * 64];
        var keyScales = stackalloc float[Positions * kvHeads];
        var valueScales = stackalloc float[Positions * kvHeads];
        for (var i = 0; i < heads * 48; i++) queries[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < Positions * kvHeads * 48; i++) keys[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < Positions * kvHeads * 64; i++) values[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < heads; i++) queryScales[i] = 0.4f + 0.1f * i;
        for (var i = 0; i < Positions * kvHeads; i++)
        {
            keyScales[i] = 0.0004f * (1 + random.Next(4));
            valueScales[i] = 0.003f * (1 + random.Next(4));
        }
        var kv = kvHeads - 1;
        var expectedOutput = stackalloc float[heads * 64];
        var expectedProbabilities = stackalloc float[heads * Positions];
        var expectedScores = stackalloc float[Attention.ScoreFloats(count)];
        Scalar.AttentionTile(Tile(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, expectedScores, expectedOutput, capture ? expectedProbabilities : null));

        var actualOutput = stackalloc float[heads * 64];
        var actualProbabilities = stackalloc float[heads * Positions];
        var actualScores = stackalloc float[Attention.ScoreFloats(count)];
        Check(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, capture, expectedOutput, expectedProbabilities, actualScores, actualOutput, actualProbabilities, 0);
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported)
            Check(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, capture, expectedOutput, expectedProbabilities, actualScores, actualOutput, actualProbabilities, 1);
        if (System.Runtime.Intrinsics.X86.AvxVnni.IsSupported)
            Check(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, capture, expectedOutput, expectedProbabilities, actualScores, actualOutput, actualProbabilities, 2);
    }

#if NEEDLE_SIMD
    [Fact]
    public void SixHeadAvx2ScoresMatchSignedDotsAndKeepGuard()
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported) return;

        const int heads = 6, dimensions = 48, lanes = 8, stride = 56, first = 1, count = 5, padded = 8;
        const float guard = -1234f;
        var queries = stackalloc sbyte[heads * dimensions];
        var keys = stackalloc sbyte[(first + count) * stride];
        var queryScales = stackalloc float[heads];
        var keyScales = stackalloc float[(first + count) * 2];
        var scores = stackalloc float[(padded + 1) * lanes];
        for (var i = 0; i < heads * dimensions; i++) queries[i] = (sbyte)((i * 73 & 255) - 128);
        for (var i = 0; i < (first + count) * stride; i++) keys[i] = (sbyte)((i * 151 + 131 & 255) - 128);
        for (var h = 0; h < heads; h++) queryScales[h] = (h + 1) * 0.125f;
        for (var p = 0; p < first + count; p++) keyScales[p * 2] = (p + 1) * 0.0009765625f;
        new Span<float>(scores, (padded + 1) * lanes).Fill(guard);

        Attention.ScoresAvx2(new AttentionTile
        {
            Queries = queries, QueryScales = queryScales, Heads = heads, Keys = keys, KeyScales = keyScales,
            KeyStride = stride, ScaleStride = 2, First = first, Count = count, Scores = scores
        });

        for (var p = 0; p < padded; p++)
        {
            var row = first + Math.Min(p, count - 1);
            for (var h = 0; h < heads; h++)
            {
                var dot = 0;
                for (var j = 0; j < dimensions; j++) dot += queries[h * dimensions + j] * keys[row * stride + j];
                Assert.Equal(dot * keyScales[row * 2] * (queryScales[h] * 0.14433756729740643f), scores[p * lanes + h]);
            }
            for (var h = heads; h < lanes; h++) Assert.Equal(0f, scores[p * lanes + h]);
        }
        for (var h = 0; h < lanes; h++) Assert.Equal(guard, scores[padded * lanes + h]);
    }
#endif

    [AvxVnniTheory]
    [InlineData(2, 6, 0, 45, true, false)]
    [InlineData(2, 6, 13, 32, false, true)]
    [InlineData(2, 3, 5, 40, true, true)]
    [InlineData(2, 5, 41, 4, false, false)]
    [InlineData(2, 2, 0, 17, true, false)]
    [InlineData(8, 1, 20, 25, false, true)]
    [InlineData(1, 6, 0, 1, true, false)]
    public void VnniTileMatchesAvx2BitForBit(int kvHeads, int heads, int first, int count, bool capture, bool partial)
    {
        var random = new Random(kvHeads * 1000 + heads * 100 + first + count);
        var queries = stackalloc sbyte[heads * 48];
        var queryScales = stackalloc float[heads];
        var keys = stackalloc sbyte[Positions * kvHeads * 48];
        var values = stackalloc sbyte[Positions * kvHeads * 64];
        var keyScales = stackalloc float[Positions * kvHeads];
        var valueScales = stackalloc float[Positions * kvHeads];
        for (var i = 0; i < heads * 48; i++) queries[i] = (sbyte)random.Next(-128, 128);
        for (var i = 0; i < Positions * kvHeads * 48; i++) keys[i] = (sbyte)random.Next(-128, 128);
        for (var i = 0; i < Positions * kvHeads * 64; i++) values[i] = (sbyte)random.Next(-128, 128);
        for (var i = 0; i < heads; i++) queryScales[i] = 0.4f + 0.1f * i;
        for (var i = 0; i < Positions * kvHeads; i++)
        {
            keyScales[i] = 0.0004f * (1 + random.Next(4));
            valueScales[i] = 0.003f * (1 + random.Next(4));
        }
        var kv = kvHeads - 1;
        var avx2Scores = stackalloc float[Attention.ScoreFloats(count)];
        var avx2Output = stackalloc float[Attention.PartialFloats];
        var avx2Probabilities = stackalloc float[heads * Positions];
        FillWithGuard(avx2Output, Attention.PartialFloats, Avx2GuardBits);
        FillWithGuard(avx2Probabilities, heads * Positions, Avx2GuardBits);
        var avx2 = Tile(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, avx2Scores, avx2Output, capture ? avx2Probabilities : null);
        var vnniScores = stackalloc float[Attention.ScoreFloats(count)];
        var vnniOutput = stackalloc float[Attention.PartialFloats];
        var vnniProbabilities = stackalloc float[heads * Positions];
        FillWithGuard(vnniOutput, Attention.PartialFloats, VnniGuardBits);
        FillWithGuard(vnniProbabilities, heads * Positions, VnniGuardBits);
        var vnni = Tile(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, vnniScores, vnniOutput, capture ? vnniProbabilities : null);
        var peaksAt = Attention.MaxTileHeads * 64;
        if (partial)
        {
            avx2.Peaks = avx2Output + peaksAt;
            avx2.Sums = avx2.Peaks + 8;
            vnni.Peaks = vnniOutput + peaksAt;
            vnni.Sums = vnni.Peaks + 8;
        }
        Attention.GroupAvx2(avx2);
        Attention.GroupVnni(vnni);

        var writtenOutputs = heads * 64;
        var comparedOutputs = AssertSameBits("output", avx2Output, vnniOutput, 0, writtenOutputs);
        var untouchedGuards = AssertGuardKept("GroupAvx2 output", avx2Output, Avx2GuardBits, writtenOutputs, peaksAt)
            + AssertGuardKept("GroupVnni output", vnniOutput, VnniGuardBits, writtenOutputs, peaksAt);
        var comparedPeaksAndSums = 0;
        if (partial)
            comparedPeaksAndSums = AssertSameBits("peak", avx2.Peaks, vnni.Peaks, 0, heads) + AssertSameBits("sum", avx2.Sums, vnni.Sums, 0, heads);
        else
            untouchedGuards += AssertGuardKept("GroupAvx2 peaks and sums", avx2Output, Avx2GuardBits, peaksAt, Attention.PartialFloats)
                + AssertGuardKept("GroupVnni peaks and sums", vnniOutput, VnniGuardBits, peaksAt, Attention.PartialFloats);

        var writtenPerHead = capture ? count : 0;
        var comparedProbabilities = 0;
        for (var h = 0; h < heads; h++)
        {
            var rowStart = h * Positions;
            var writtenStart = rowStart + first;
            var writtenEnd = writtenStart + writtenPerHead;
            var rowEnd = rowStart + Positions;
            comparedProbabilities += AssertSameBits("probability", avx2Probabilities, vnniProbabilities, writtenStart, writtenEnd);
            untouchedGuards += AssertGuardKept("GroupAvx2 probability", avx2Probabilities, Avx2GuardBits, rowStart, writtenStart)
                + AssertGuardKept("GroupAvx2 probability", avx2Probabilities, Avx2GuardBits, writtenEnd, rowEnd)
                + AssertGuardKept("GroupVnni probability", vnniProbabilities, VnniGuardBits, rowStart, writtenStart)
                + AssertGuardKept("GroupVnni probability", vnniProbabilities, VnniGuardBits, writtenEnd, rowEnd);
        }
        output.WriteLine($"AvxVnni {System.Runtime.Intrinsics.X86.AvxVnni.IsSupported}: GroupVnni matched GroupAvx2 bit for bit on " +
            $"{comparedOutputs} outputs, {comparedPeaksAndSums} peaks and sums and {comparedProbabilities} probabilities; " +
            $"{untouchedGuards} guard slots outside them were left untouched");

        if (kvHeads == 2 && heads == 6 && first == 0 && count == 45 && capture && !partial)
            ForcedAvx2GroupedAttentionProbe.Verify(output);
    }

#if NEEDLE_SIMD
    public sealed class WideAttentionTheoryAttribute : TheoryAttribute
    {
        public WideAttentionTheoryAttribute()
        {
            if (!Simd.Wide) Skip = "Wide attention needs an enabled AVX-512 backend.";
        }
    }

    [WideAttentionTheory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(80)]
    [InlineData(83)]
    [InlineData(1025)]
    public void WideWeightedSoftmaxMatchesUnscaledSumsAndScaledScores(int count)
    {
        const int first = 3, stride = 2;
        var scales = stackalloc float[(first + count) * stride];
        var stock = stackalloc float[Attention.ScoreFloats(count)];
        var fused = stackalloc float[Attention.ScoreFloats(count)];
        var random = new Random(41 + count);
        for (var i = 0; i < (first + count) * stride; i++)
            scales[i] = 0.003f * (1 + random.Next(100));
        FillWithGuard(fused, Attention.ScoreFloats(count), Avx2GuardBits);
        for (var i = 0; i < count * 8; i++)
            stock[i] = fused[i] = i % 23 == 0 ? -110f : (float)(random.NextDouble() * 10 - 5);
        var tile = new AttentionTile { Heads = 6, First = first, Count = count, ScaleStride = stride, ValueScales = scales + 1, Scores = fused };
        var expected = Attention.ExponentiateAcrossPositions(stock, count, out var peak);
        var actual = Attention.ExponentiateWeighted(tile, out var newPeak);
        for (var lane = 0; lane < 8; lane++)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(peak[lane]), BitConverter.SingleToInt32Bits(newPeak[lane]));
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[lane]), BitConverter.SingleToInt32Bits(actual[lane]));
        }
        for (var i = 0; i < count * 8; i++)
        {
            var scaled = stock[i] * scales[(first + i / 8) * stride + 1];
            Assert.Equal(BitConverter.SingleToInt32Bits(scaled), BitConverter.SingleToInt32Bits(fused[i]));
        }
        AssertGuardKept("ExponentiateWeighted", fused, Avx2GuardBits, count * 8, Attention.ScoreFloats(count));
    }

    [WideAttentionTheory]
    [InlineData(0, 1)]
    [InlineData(5, 2)]
    [InlineData(11, 3)]
    [InlineData(41, 4)]
    [InlineData(9, 17)]
    [InlineData(13, 32)]
    [InlineData(0, 45)]
    public void WideFourHeadValuesMatchAvx2BitForBit(int first, int count)
    {
        const int heads = 4;
        const int valueWidth = 64;
        const int lanes = 8;
        const int valueStride = 2 * valueWidth;
        const int outputSize = heads * valueWidth + 2 * lanes;
        var random = new Random(first * 100 + count);
        var values = stackalloc sbyte[Positions * valueStride];
        var valueScales = stackalloc float[Positions * 2];
        var narrowWeights = stackalloc float[Attention.ScoreFloats(count)];
        var wideWeights = stackalloc float[Attention.ScoreFloats(count)];
        var inverse = stackalloc float[lanes];
        var narrow = stackalloc float[outputSize];
        var wide = stackalloc float[outputSize];
        for (var i = 0; i < Positions * valueStride; i++) values[i] = (sbyte)random.Next(-128, 128);
        for (var i = 0; i < Positions * 2; i++) valueScales[i] = 0.001f * (1 + random.Next(17));
        for (var h = 0; h < lanes; h++) inverse[h] = 0.5f + 0.1f * h;
        for (var position = 0; position < count; position++)
            for (var h = 0; h < lanes; h++)
            {
                var index = position * lanes + h;
                var weight = (position + h) % 7 == 0 ? 0f : random.NextSingle();
                wideWeights[index] = weight;
                narrowWeights[index] = weight * valueScales[2 * (first + position) + 1];
            }
        FillWithGuard(narrow, outputSize, Avx2GuardBits);
        FillWithGuard(wide, outputSize, Avx2GuardBits);
        var tile = new AttentionTile
        {
            Heads = heads, Values = values + valueWidth, ValueStride = valueStride,
            ValueScales = valueScales + 1, ScaleStride = 2, First = first, Count = count,
            Scores = narrowWeights, Output = narrow + lanes,
        };
        for (var dim = 0; dim < valueWidth; dim += 32)
        {
            Attention.AccumulateFloat<ThreeHeads>(tile, inverse, 0, dim);
            Attention.AccumulateFloat<OneHead>(tile, inverse, 3, dim);
        }
        tile.Scores = wideWeights;
        tile.Output = wide + lanes;
        Attention.ValuesFloat(tile, inverse);
        for (var i = 0; i < outputSize; i++)
        {
            var expected = BitConverter.SingleToInt32Bits(narrow[i]);
            var actual = BitConverter.SingleToInt32Bits(wide[i]);
            Assert.True(expected == actual, $"Slot {i - lanes}: AVX2 {expected:X8}, AVX-512 {actual:X8}");
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(45)]
    public void WideSixHeadValuesMatchAvx2BitForBit(int count)
    {
        if (!Simd.Wide) return;
        var random = new Random(count);
        var values = stackalloc sbyte[Positions * 2 * 64];
        for (var i = 0; i < Positions * 2 * 64; i++) values[i] = (sbyte)random.Next(-127, 128);
        var scores = stackalloc float[Attention.ScoreFloats(count)];
        for (var i = 0; i < count * 8; i++) scores[i] = (float)random.NextDouble();
        var inverse = stackalloc float[8];
        for (var h = 0; h < 8; h++) inverse[h] = 0.5f + 0.1f * h;
        var narrow = stackalloc float[6 * 64];
        var wide = stackalloc float[6 * 64];
        var tile = new AttentionTile { Heads = 6, Values = values + 64, ValueStride = 128, First = 0, Count = count, Scores = scores, Output = narrow };
        for (var dim = 0; dim < 64; dim += 16) Attention.AccumulateFloatSix(tile, inverse, dim);
        tile.Output = wide;
        Attention.AccumulateFloatSixWide(tile, inverse);
        for (var i = 0; i < 6 * 64; i++) Assert.Equal(narrow[i], wide[i]);
    }
#endif

    static AttentionTile Tile(
        sbyte* queries, float* queryScales, int heads, sbyte* keys, float* keyScales, sbyte* values, float* valueScales,
        int kvHeads, int kv, int first, int count, float* scores, float* output, float* probabilities) => new()
    {
        Queries = queries, QueryScales = queryScales, Heads = heads,
        Keys = keys + kv * 48, KeyScales = keyScales + kv, Values = values + kv * 64, ValueScales = valueScales + kv,
        KeyStride = kvHeads * 48, ValueStride = kvHeads * 64, ScaleStride = kvHeads, First = first, Count = count,
        Scores = scores, Output = output, Probabilities = probabilities, ProbabilityStride = Positions,
    };

    static void FillWithGuard(float* slots, int length, int guardBits)
    {
        for (var i = 0; i < length; i++) ((int*)slots)[i] = guardBits;
    }

    static int AssertSameBits(string slot, float* avx2Slots, float* vnniSlots, int start, int end)
    {
        for (var i = start; i < end; i++)
        {
            var avx2Bits = ((int*)avx2Slots)[i];
            var vnniBits = ((int*)vnniSlots)[i];
            Assert.True(avx2Bits == vnniBits, $"{slot} {i}: GroupVnni {vnniSlots[i]} ({vnniBits:X8}) vs GroupAvx2 {avx2Slots[i]} ({avx2Bits:X8})");
        }
        return end - start;
    }

    static int AssertGuardKept(string slot, float* slots, int guardBits, int start, int end)
    {
        for (var i = start; i < end; i++)
        {
            var bits = ((int*)slots)[i];
            Assert.True(bits == guardBits, $"{slot} {i} lies outside the written slice but changed from {guardBits:X8} to {bits:X8}");
        }
        return end - start;
    }

    static void Check(
        sbyte* queries, float* queryScales, int heads, sbyte* keys, float* keyScales, sbyte* values, float* valueScales,
        int kvHeads, int kv, int first, int count, bool capture, float* expectedOutput, float* expectedProbabilities,
        float* scores, float* output, float* probabilities, int variant)
    {
        for (var i = 0; i < heads * 64; i++) output[i] = float.NaN;
        for (var i = 0; i < heads * Positions; i++) probabilities[i] = 0f;
        var tile = Tile(queries, queryScales, heads, keys, keyScales, values, valueScales, kvHeads, kv, first, count, scores, output, capture ? probabilities : null);
        if (variant == 0) Attention.Run(tile);
        else if (variant == 1) Attention.GroupAvx2(tile);
        else Attention.GroupVnni(tile);
        var peak = 0f;
        for (var i = 0; i < heads * 64; i++) peak = MathF.Max(peak, MathF.Abs(expectedOutput[i]));
        var tolerance = 2e-5f;
        for (var i = 0; i < heads * 64; i++) Assert.InRange(output[i] - expectedOutput[i], -tolerance * peak, tolerance * peak);
        if (!capture) return;
        for (var i = 0; i < heads * Positions; i++) Assert.InRange(probabilities[i] - expectedProbabilities[i], -1e-5f, 1e-5f);
    }
}

public sealed unsafe class AttentionBatchTests
{
    const int Capacity = 260;

    [Fact]
    public void SlotWithoutPersistentPartialsRunsSplitAttentionOnStack()
    {
        if (!Attention.CanSplitPositions) return;
        const int heads = 12, kvHeads = 2, positions = 64;
        using var pool = new Pool(4);
        var queries = stackalloc sbyte[heads * 48];
        var keys = stackalloc sbyte[positions * kvHeads * 48];
        var values = stackalloc sbyte[positions * kvHeads * 64];
        var scales = stackalloc float[positions * kvHeads];
        var arrivals = stackalloc int[kvHeads];
        var expected = stackalloc float[heads * 64];
        var actual = stackalloc float[heads * 64];
        new Span<sbyte>(queries, heads * 48).Fill(1);
        new Span<float>(scales, positions * kvHeads).Fill(0.1f);
        for (var i = 0; i < positions * kvHeads * 48; i++) keys[i] = (sbyte)(i % 17);
        for (var i = 0; i < positions * kvHeads * 64; i++) values[i] = (sbyte)(i % 31);
        var batch = new AttentionBatch
        {
            Queries = queries, QueryScales = scales, Keys = keys, KeyScales = scales, Values = values, ValueScales = scales,
            Heads = heads, KvHeads = kvHeads, QkDim = 48, VDim = 64, Position = positions - 1, Capacity = positions, CausalRows = true,
        };
        var reference = batch;
        reference.Output = expected;
        AttentionBatch.Run(pool, &reference, 1);
        batch.Output = actual;
        Assert.False(AttentionBatch.TryPlanSlot(pool, &batch, 1, null, arrivals));
        for (var i = 0; i < heads * 64; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
    }

    [Theory]
    [InlineData(1, 12, 2, 1, 150, 0, 0, false)]
    [InlineData(4, 12, 2, 1, 150, 0, 0, false)]
    [InlineData(4, 12, 2, 1, 20, 0, 0, false)]
    [InlineData(4, 12, 2, 1, 95, 0, 0, false)]
    [InlineData(8, 12, 2, 1, 200, 0, 0, false)]
    [InlineData(4, 12, 2, 1, 200, 64, 0, false)]
    [InlineData(4, 12, 2, 5, 40, 0, 0, false)]
    [InlineData(1, 12, 2, 5, 40, 0, 0, false)]
    [InlineData(4, 12, 2, 3, 100, 32, 0, false)]
    [InlineData(4, 8, 8, 3, 0, 0, 70, true)]
    [InlineData(4, 8, 8, 9, 0, 0, 9, false)]
    [InlineData(4, 12, 1, 2, 30, 0, 0, false)]
    [InlineData(2, 6, 1, 1, 90, 0, 0, false)]
    public void BatchMatchesScalarReference(int threads, int heads, int kvHeads, int tokens, int position, int window, int frames, bool capture)
    {
        var random = new Random(heads * 31 + tokens * 7 + position);
        var queries = new sbyte[tokens * heads * 48];
        var queryScales = new float[tokens * heads];
        var keys = new sbyte[Capacity * kvHeads * 48];
        var values = new sbyte[Capacity * kvHeads * 64];
        var keyScales = new float[Capacity * kvHeads];
        var valueScales = new float[Capacity * kvHeads];
        for (var i = 0; i < queries.Length; i++) queries[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < keys.Length; i++) keys[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < values.Length; i++) values[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < queryScales.Length; i++) queryScales[i] = 0.3f + 0.05f * (i % 7);
        for (var i = 0; i < keyScales.Length; i++) { keyScales[i] = 0.0003f * (1 + random.Next(4)); valueScales[i] = 0.003f * (1 + random.Next(4)); }
        var expected = new float[tokens * heads * 64];
        var expectedProbabilities = new float[tokens * heads * Math.Max(frames, 1)];
        var actual = new float[expected.Length];
        var actualProbabilities = new float[expectedProbabilities.Length];
        using var pool = new Pool(threads);
        fixed (sbyte* q = queries, k = keys, v = values)
        fixed (float* qs = queryScales, ks = keyScales, vs = valueScales, e = expected, ep = expectedProbabilities, a = actual, ap = actualProbabilities)
        {
            var scores = stackalloc float[Capacity + 16];
            var group = heads / kvHeads;
            for (var t = 0; t < tokens; t++)
                for (var h = 0; h < heads; h++)
                {
                    var kv = h / group;
                    var p = position + t;
                    var first = window == 0 ? 0 : Math.Max(0, p - window + 1);
                    var last = frames > 0 ? frames - 1 : p;
                    Scalar.AttentionHead(
                        q + (t * heads + h) * 48, qs[t * heads + h], k + kv * 48, ks + kv, v + kv * 64, vs + kv,
                        kvHeads * 48, kvHeads * 64, kvHeads, first, last, scores, e + (t * heads + h) * 64,
                        capture ? ep + (t * heads + h) * frames : null);
                }
            var batch = new AttentionBatch
            {
                Queries = q, QueryScales = qs, Keys = k, KeyScales = ks, Values = v, ValueScales = vs, Output = a,
                Probabilities = capture ? ap : null, Heads = heads, KvHeads = kvHeads, QkDim = 48, VDim = 64,
                Position = position, Window = window, Capacity = Capacity, Frames = frames,
            };
            AttentionBatch.Run(pool, &batch, tokens);
        }
        var tolerance = 3e-5f;
        for (var unit = 0; unit < tokens * heads; unit++)
        {
            var peak = 0f;
            for (var d = 0; d < 64; d++) peak = MathF.Max(peak, MathF.Abs(expected[unit * 64 + d]));
            for (var d = 0; d < 64; d++) Assert.InRange(actual[unit * 64 + d] - expected[unit * 64 + d], -tolerance * peak, tolerance * peak);
        }
        if (capture)
            for (var i = 0; i < actualProbabilities.Length; i++) Assert.InRange(actualProbabilities[i] - expectedProbabilities[i], -1e-5f, 1e-5f);
    }

    [Theory]
    [InlineData(12, 2, 1)]
    [InlineData(12, 2, 30)]
    [InlineData(8, 2, 1)]
    [InlineData(8, 2, 62)]
    [InlineData(14, 2, 5)]
    [InlineData(6, 2, 9)]
    [InlineData(62, 2, 1)]
    [InlineData(62, 2, 62)]
    public void ShortRowsAreBitIdenticalAtEveryThreadCount(int heads, int kvHeads, int position)
    {
        var random = new Random(heads * 31 + position);
        var queries = new sbyte[heads * 48];
        var queryScales = new float[heads];
        var keys = new sbyte[Capacity * kvHeads * 48];
        var values = new sbyte[Capacity * kvHeads * 64];
        var keyScales = new float[Capacity * kvHeads];
        var valueScales = new float[Capacity * kvHeads];
        for (var i = 0; i < queries.Length; i++) queries[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < keys.Length; i++) keys[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < values.Length; i++) values[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < queryScales.Length; i++) queryScales[i] = 0.3f + 0.05f * (i % 7);
        for (var i = 0; i < keyScales.Length; i++) { keyScales[i] = 0.0003f * (1 + random.Next(4)); valueScales[i] = 0.003f * (1 + random.Next(4)); }
        var expected = new float[heads * 64];
        var actual = new float[heads * 64];
        fixed (sbyte* q = queries, k = keys, v = values)
        fixed (float* qs = queryScales, ks = keyScales, vs = valueScales, e = expected, a = actual)
        {
            for (var threads = 1; threads <= 16; threads++)
            {
                var batch = new AttentionBatch
                {
                    Queries = q, QueryScales = qs, Keys = k, KeyScales = ks, Values = v, ValueScales = vs, Output = threads == 1 ? e : a,
                    Heads = heads, KvHeads = kvHeads, QkDim = 48, VDim = 64, Position = position, Capacity = Capacity,
                };
                batch.Plan(threads, 1, null, null);
                if (threads == 1)
                {
                    var group = heads / kvHeads;
                    var minimumTiles = (group + Attention.MaxTileHeads - 1) / Attention.MaxTileHeads;
                    Assert.Equal(kvHeads * minimumTiles, batch.TeamTasks);
                }
                for (var task = 0; task < batch.TeamTasks; task++) AttentionBatch.RunTask(&batch, task);
                if (threads == 1) continue;
                for (var i = 0; i < expected.Length; i++)
                    Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                        $"threads {threads}: value {i} is {actual[i]:r}, {expected[i]:r} at 1 thread");
            }
        }
    }

    [Theory]
    [InlineData(0, 2)]
    [InlineData(1, 3)]
    [InlineData(2, 2)]
    public void SplitPartialsMergeToTheWholeResult(int variant, int pieces)
    {
        if (!System.Runtime.Intrinsics.X86.Avx2.IsSupported || !System.Runtime.Intrinsics.X86.Fma.IsSupported) return;
        if (variant == 2 && !System.Runtime.Intrinsics.X86.AvxVnni.IsSupported) return;
        const int positions = 101;
        const int heads = 6;
        var random = new Random(pieces * 13 + variant);
        var queries = stackalloc sbyte[heads * 48];
        var queryScales = stackalloc float[heads];
        var keys = stackalloc sbyte[positions * 48];
        var values = stackalloc sbyte[positions * 64];
        var keyScales = stackalloc float[positions];
        var valueScales = stackalloc float[positions];
        for (var i = 0; i < heads * 48; i++) queries[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < positions * 48; i++) keys[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < positions * 64; i++) values[i] = (sbyte)random.Next(-127, 128);
        for (var i = 0; i < heads; i++) queryScales[i] = 0.4f + 0.1f * i;
        for (var i = 0; i < positions; i++) { keyScales[i] = 0.0005f * (1 + random.Next(4)); valueScales[i] = 0.003f * (1 + random.Next(4)); }
        var whole = stackalloc float[heads * 64];
        var wholeScores = stackalloc float[Attention.ScoreFloats(positions)];
        var merged = stackalloc float[heads * 64];
        var partials = stackalloc float[pieces * Attention.PartialFloats];
        Run(variant, queries, queryScales, keys, keyScales, values, valueScales, 0, positions, wholeScores, whole, null);
        var length = (positions + pieces - 1) / pieces;
        var scores = stackalloc float[Attention.ScoreFloats(length)];
        for (var piece = 0; piece < pieces; piece++)
        {
            var begin = piece * length;
            var count = Math.Min(length, positions - begin);
            Run(variant, queries, queryScales, keys, keyScales, values, valueScales, begin, count, scores, partials + piece * Attention.PartialFloats, partials + piece * Attention.PartialFloats);
        }
        Attention.MergePartials(partials, pieces, heads, merged);
        var peak = 0f;
        for (var i = 0; i < heads * 64; i++) peak = MathF.Max(peak, MathF.Abs(whole[i]));
        var tolerance = 3e-5f;
        for (var i = 0; i < heads * 64; i++) Assert.InRange(merged[i] - whole[i], -tolerance * peak, tolerance * peak);
    }

    static void Run(
        int variant, sbyte* queries, float* queryScales, sbyte* keys, float* keyScales, sbyte* values, float* valueScales,
        int first, int count, float* scores, float* output, float* partial)
    {
        var tile = new AttentionTile
        {
            Queries = queries, QueryScales = queryScales, Heads = 6, Keys = keys, KeyScales = keyScales, Values = values, ValueScales = valueScales,
            KeyStride = 48, ValueStride = 64, ScaleStride = 1, First = first, Count = count, Scores = scores, Output = output,
        };
        if (partial != null)
        {
            tile.Peaks = partial + Attention.MaxTileHeads * 64;
            tile.Sums = tile.Peaks + 8;
        }
        if (variant == 2) Attention.GroupVnni(tile);
        else Attention.GroupAvx2(tile);
    }
}

public sealed unsafe class HadamardMlpTests : IDisposable
{
    readonly System.Collections.Generic.List<nint> allocations = new();

    public void Dispose()
    {
        foreach (var allocation in allocations) Mem.Free((void*)allocation);
    }

    float* Allocate(int count, Random random, float spread, float offset = 0f)
    {
        var block = (float*)Mem.AllocZeroed((nuint)count * sizeof(float));
        allocations.Add((nint)block);
        for (var i = 0; i < count; i++) block[i] = offset + spread * (float)(random.NextDouble() * 2 - 1);
        return block;
    }

    int* Permutation(int count, Random random)
    {
        var block = (int*)Mem.AllocZeroed((nuint)count * sizeof(int));
        allocations.Add((nint)block);
        for (var i = 0; i < count; i++) block[i] = i;
        for (var i = count - 1; i > 0; i--)
        {
            var j = random.Next(i + 1);
            (block[i], block[j]) = (block[j], block[i]);
        }
        return block;
    }

    MlpBatch* Batch(int dim, int rows, int cols, float scale, int seed)
    {
        var random = new Random(seed);
        var width = rows * cols;
        var weights = (float**)Mem.AllocZeroed(13 * (nuint)sizeof(float*));
        allocations.Add((nint)weights);
        weights[0] = Allocate(dim, random, 0.5f, 1f);
        weights[1] = Allocate(width, random, 0.5f, 1f);
        weights[2] = Allocate(width, random, 0.2f);
        weights[3] = Allocate(width, random, 0.5f, 1f);
        weights[4] = Allocate(dim, random, 0.5f, 1f);
        weights[5] = Allocate(rows * rows, random, 0.3f);
        weights[6] = Allocate(cols * cols, random, 0.3f);
        weights[7] = Allocate(rows * rows, random, 0.3f);
        weights[8] = Allocate(cols * cols, random, 0.3f);
        weights[9] = Allocate(rows * rows, random, 0.3f);
        weights[10] = Allocate(cols * cols, random, 0.3f);
        weights[11] = Allocate(dim * 8, random, 0.1f);
        weights[12] = Allocate(8 * width, random, 0.3f);
        var batch = (MlpBatch*)Mem.AllocZeroed((nuint)sizeof(MlpBatch));
        allocations.Add((nint)batch);
        *batch = new MlpBatch
        {
            Weights = (MlpWeights*)weights, PreNorm = Allocate(dim, random, 0.3f),
            PermA = Permutation(width, random), PermB = Permutation(width, random),
            Residual = null, Dim = dim, Rows = rows, Cols = cols, Scale = scale,
        };
        return batch;
    }

    static double[] Product(double[] z, float* left, float* right, int rows, int cols)
    {
        var middle = new double[rows * cols];
        var result = new double[rows * cols];
        for (var k = 0; k < rows; k++)
            for (var c = 0; c < cols; c++)
                for (var i = 0; i < rows; i++) middle[k * cols + c] += (double)left[i * rows + k] * z[i * cols + c];
        for (var k = 0; k < rows; k++)
            for (var c = 0; c < cols; c++)
                for (var j = 0; j < cols; j++) result[k * cols + c] += middle[k * cols + j] * right[j * cols + c];
        return result;
    }

    static double[] Reference(MlpBatch* batch, float* residual)
    {
        var w = batch->Weights;
        var dim = batch->Dim;
        var width = batch->Width;
        double energy = 0;
        for (var i = 0; i < dim; i++) energy += (double)residual[i] * residual[i];
        var inverse = 1 / Math.Sqrt(energy / dim + 1e-6);
        var normalized = new double[dim];
        for (var i = 0; i < dim; i++) normalized[i] = (1 + (double)batch->PreNorm[i]) * residual[i] * inverse;
        var logits = new double[8];
        for (var j = 0; j < 8; j++)
            for (var i = 0; i < dim; i++) logits[j] += normalized[i] * w->CondV[i * 8 + j];
        var peak = logits.Max();
        var weights = logits.Select(l => Math.Exp(l - peak)).ToArray();
        var total = weights.Sum();
        for (var j = 0; j < 8; j++) weights[j] /= total;

        var first = new double[width];
        for (var i = 0; i < dim; i++) first[i] = normalized[i] * w->D1[i];
        var firstProduct = Product(first, w->W1A, w->W1B, batch->Rows, batch->Cols);
        var second = new double[width];
        for (var n = 0; n < width; n++)
        {
            var condition = 1.0;
            for (var j = 0; j < 8; j++) condition += weights[j] * w->CondU[j * width + n];
            var v = w->D2[n] * condition * firstProduct[batch->PermA[n]] + w->B2[n];
            second[n] = v / (1 + Math.Exp(-v));
        }
        var secondProduct = Product(second, w->W2A, w->W2B, batch->Rows, batch->Cols);
        var third = new double[width];
        for (var n = 0; n < width; n++) third[n] = secondProduct[batch->PermB[n]] * w->D3[n];
        var thirdProduct = Product(third, w->W3A, w->W3B, batch->Rows, batch->Cols);
        var expected = new double[dim];
        for (var i = 0; i < dim; i++) expected[i] = residual[i] + batch->Scale * thirdProduct[i] * w->D4[i];
        return expected;
    }

    static float[] Run(MlpBatch* batch, float[] initial, int tokens, int threads)
    {
        var dim = batch->Dim;
        var residual = (float*)Mem.AllocZeroed((nuint)(tokens * dim) * sizeof(float));
        try
        {
            for (var i = 0; i < tokens * dim; i++) residual[i] = initial[i];
            batch->Residual = residual;
            using var pool = new Pool(threads);
            MlpBatch.Run(pool, batch, tokens);
            var result = new float[tokens * dim];
            for (var i = 0; i < result.Length; i++) result[i] = residual[i];
            return result;
        }
        finally { Mem.Free(residual); }
    }

    static float[] Initial(int count, int seed)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
    }

    [Theory]
    [InlineData(768, 32, 32, 1, 1)]
    [InlineData(768, 32, 32, 4, 1)]
    [InlineData(768, 32, 32, 4, 2)]
    [InlineData(768, 32, 32, 4, 7)]
    [InlineData(96, 8, 16, 3, 1)]
    [InlineData(48, 8, 8, 4, 1)]
    [InlineData(32, 8, 8, 1, 3)]
    public void MatchesDoublePrecisionReference(int dim, int rows, int cols, int threads, int tokens)
    {
        var batch = Batch(dim, rows, cols, 0.5f, 11);
        var initial = Initial(tokens * dim, 5);
        var actual = Run(batch, initial, tokens, threads);
        var scratch = (float*)Mem.AllocZeroed((nuint)(tokens * dim) * sizeof(float));
        try
        {
            for (var t = 0; t < tokens; t++)
            {
                for (var i = 0; i < dim; i++) scratch[t * dim + i] = initial[t * dim + i];
                var expected = Reference(batch, scratch + t * dim);
                for (var i = 0; i < dim; i++) Assert.InRange(actual[t * dim + i], expected[i] - 2e-4 * (1 + Math.Abs(expected[i])), expected[i] + 2e-4 * (1 + Math.Abs(expected[i])));
            }
        }
        finally { Mem.Free(scratch); }
    }

    [Fact]
    public void NonSquareHadamardMatchesReferenceRepeatedly()
    {
        foreach (var (dim, rows, cols) in new[] { (96, 8, 16), (48, 16, 8) })
            foreach (var threads in new[] { 1, 2, 3, 4 })
                foreach (var tokens in new[] { 1, 2 })
                    for (var iter = 0; iter < 25; iter++)
                    {
                        var batch = Batch(dim, rows, cols, 0.5f, 1000 + iter);
                        var initial = Initial(tokens * dim, 2000 + iter);
                        var actual = Run(batch, initial, tokens, threads);
                        var scratch = (float*)Mem.AllocZeroed((nuint)(tokens * dim) * sizeof(float));
                        try
                        {
                            for (var t = 0; t < tokens; t++)
                            {
                                for (var i = 0; i < dim; i++) scratch[t * dim + i] = initial[t * dim + i];
                                var expected = Reference(batch, scratch + t * dim);
                                for (var i = 0; i < dim; i++)
                                {
                                    Assert.False(float.IsNaN(actual[t * dim + i]), $"NaN at dim={dim} rows={rows} cols={cols} threads={threads} tokens={tokens} iter={iter} index={i}");
                                    Assert.InRange(actual[t * dim + i], expected[i] - 2e-4 * (1 + Math.Abs(expected[i])), expected[i] + 2e-4 * (1 + Math.Abs(expected[i])));
                                }
                            }
                        }
                        finally { Mem.Free(scratch); }
                    }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    public void ResultIsIdenticalForEveryThreadCount(int tokens)
    {
        var batch = Batch(768, 32, 32, 1f, 21);
        var initial = Initial(tokens * 768, 9);
        var serial = Run(batch, initial, tokens, 1);
        foreach (var threads in new[] { 2, 3, 4, 8 })
            Assert.Equal(serial, Run(batch, initial, tokens, threads));
    }

    struct TeamMlpJob
    {
        public MlpBatch* Batch;
        public float* Residual;
        public float* Output;
        public float* Private;
        public float* Back;
        public float* Tiles;
        public TeamBarrier* Barrier;
        public int PrivateStride;
        public int Members;
        public int ShareConditioning;
    }

    static void RunTeamMlp(void* context, int member)
    {
        var job = (TeamMlpJob*)context;
        var dim = job->Batch->Dim;
        var residual = job->Private + (long)member * job->PrivateStride;
        Buffer.MemoryCopy(job->Residual, residual, dim * 4, dim * 4);
        var scratch = residual + ((dim + 15) & ~15);
        var tiles = job->Tiles + member * Math.Max(128, 4 * job->Batch->Cols);
        var shared = job->ShareConditioning != 0 ? job->Private + ((dim + 15) & ~15) : null;
        HadamardMlp.ApplyTeam(job->Batch, residual, job->Output, scratch, job->Back, tiles, job->Barrier, member, job->Members, shared);
    }

    [Theory]
    [InlineData(768, 32, 32, false)]
    [InlineData(640, 32, 32, false)]
    [InlineData(96, 8, 16, false)]
    [InlineData(768, 32, 32, true)]
    [InlineData(640, 32, 32, true)]
    [InlineData(96, 8, 16, true)]
    public void TeamSplitIsBitIdenticalToApply(int dim, int rows, int cols, bool shareConditioning)
    {
        if (!HadamardMlp.CanSplit(rows, cols)) return;
        var batch = Batch(dim, rows, cols, 0.75f, 31);
        var initial = Initial(dim, 17);
        var width = rows * cols;
        var expected = new float[dim];
        var serialScratch = (float*)Mem.AllocZeroed((nuint)(HadamardMlp.ScratchFloats(dim, width) + 4 * cols + 64) * sizeof(float));
        allocations.Add((nint)serialScratch);
        fixed (float* e = expected)
        {
            for (var i = 0; i < dim; i++) e[i] = initial[i];
            var tile = (float*)(((nuint)(serialScratch + HadamardMlp.ScratchFloats(dim, width)) + 31) & ~(nuint)31);
            HadamardMlp.Apply(batch, e, serialScratch, tile);
        }
        foreach (var threads in new[] { 1, 2, 3, 4, 5, 8 })
        {
            using var pool = new Pool(threads);
            var members = Math.Max(1, pool.Members);
            var privateStride = ((dim + 15) & ~15) + ((HadamardMlp.ScratchFloats(dim, width) + 15) & ~15);
            var input = Allocate(dim, new Random(0), 0f);
            var output = Allocate(dim, new Random(0), 0f);
            for (var i = 0; i < dim; i++) input[i] = initial[i];
            var job = (TeamMlpJob*)Mem.AllocZeroed((nuint)sizeof(TeamMlpJob));
            var barrier = (TeamBarrier*)Mem.AllocZeroed((nuint)sizeof(TeamBarrier));
            allocations.Add((nint)job);
            allocations.Add((nint)barrier);
            job->Batch = batch;
            job->Residual = input;
            job->Output = output;
            job->Private = Allocate(members * privateStride + 16, new Random(0), 0f);
            job->Back = Allocate(HadamardMlp.TeamBackFloats(width) + 16, new Random(0), 0f);
            job->Tiles = (float*)(((nuint)Allocate(members * Math.Max(128, 4 * cols) + 16, new Random(0), 0f) + 31) & ~(nuint)31);
            job->Barrier = barrier;
            job->PrivateStride = privateStride;
            job->Members = members;
            job->ShareConditioning = shareConditioning ? 1 : 0;
            pool.RunTeam(&RunTeamMlp, job, barrier);
            for (var i = 0; i < dim; i++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(output[i]), $"threads {threads} index {i}: {expected[i]} vs {output[i]}");
        }
    }

    [Theory]
    [InlineData(32, 32, 24, 32)]
    [InlineData(32, 32, 32, 24)]
    [InlineData(16, 32, 16, 16)]
    [InlineData(8, 16, 8, 4)]
    public void KroneckerProductMatchesScalarReference(int rows, int cols, int activeRows, int resultRows)
    {
        var random = new Random(rows * 100 + cols);
        var width = rows * cols;
        var z = Allocate(width, random, 1f);
        var left = Allocate(rows * rows, random, 1f);
        var right = Allocate(cols * cols, random, 1f);
        for (var i = activeRows * cols; i < width; i++) z[i] = 0f;
        var expected = (float*)Mem.AllocZeroed((nuint)width * sizeof(float));
        var actual = (float*)Mem.AllocZeroed((nuint)width * sizeof(float));
        allocations.Add((nint)expected);
        allocations.Add((nint)actual);
        Scalar.Kron(z, activeRows, left, right, rows, cols, resultRows, expected);
        HadamardMlp.Kron(z, activeRows, left, right, rows, cols, resultRows, actual);
        for (var i = 0; i < resultRows * cols; i++) Assert.InRange(actual[i], expected[i] - 1e-4 * (1 + Math.Abs(expected[i])), expected[i] + 1e-4 * (1 + Math.Abs(expected[i])));
    }

    [Fact]
    public void SkippingZeroInputRowsDoesNotChangeTheProduct()
    {
        var random = new Random(3);
        var z = Allocate(1024, random, 1f);
        var left = Allocate(1024, random, 1f);
        var right = Allocate(1024, random, 1f);
        for (var i = 24 * 32; i < 1024; i++) z[i] = 0f;
        var skipped = (float*)Mem.AllocZeroed(1024 * sizeof(float));
        var full = (float*)Mem.AllocZeroed(1024 * sizeof(float));
        allocations.Add((nint)skipped);
        allocations.Add((nint)full);
        HadamardMlp.Kron(z, 24, left, right, 32, 32, 32, skipped);
        HadamardMlp.Kron(z, 32, left, right, 32, 32, 32, full);
        for (var i = 0; i < 1024; i++) Assert.Equal(full[i], skipped[i]);
    }

#if NEEDLE_SIMD
    [Fact]
    public void WideKroneckerProductMatchesAvx2BitForBit()
    {
        if (!Simd.Wide) return;
        var random = new Random(8);
        var z = Allocate(1024, random, 1f);
        var left = Allocate(1024, random, 1f);
        var right = Allocate(1024, random, 1f);
        var narrow = (float*)Mem.AllocZeroed(1024 * sizeof(float));
        var wide = (float*)Mem.AllocZeroed(1024 * sizeof(float));
        allocations.Add((nint)narrow);
        allocations.Add((nint)wide);
        HadamardMlp.KronAvx2(z, 32, left, right, 32, 32, 32, narrow);
        HadamardMlp.KronAvx512(z, 32, left, right, 32, 32, 32, wide);
        for (var i = 0; i < 1024; i++) Assert.Equal(narrow[i], wide[i]);
    }
#endif
}
public sealed unsafe class FusedKernelTests
{
    static void Fill(float* x, int n, Random random, float magnitude)
    {
        for (var i = 0; i < n; i++) x[i] = ((float)random.NextDouble() - 0.5f) * magnitude;
    }

    static void ExpectBits(float* expected, float* actual, int n)
    {
        for (var i = 0; i < n; i++) Assert.Equal(expected[i], actual[i]);
    }

    [Theory]
    [InlineData(768)]
    [InlineData(3072)]
    public void RmsFakeA8MatchesRmsThenFake(int n)
    {
        var random = new Random(13);
        var x = stackalloc float[n];
        var expected = stackalloc float[n];
        var actual = stackalloc float[n];
        Fill(x, n, random, 4f);
        for (var i = 0; i < n; i++) expected[i] = actual[i] = x[i];
        Ops.RmsUnit(expected, n, expected);
        Quant.FakeA8(expected, n);
        Ops.RmsFakeA8(actual, n, actual);
        ExpectBits(expected, actual, n);
    }

    [Theory]
    [InlineData(768)]
    [InlineData(3072)]
    public void CenteredRmsFakeA8MatchesNormThenFake(int n)
    {
        var random = new Random(17);
        var x = stackalloc float[n];
        var scale = stackalloc float[n];
        var expected = stackalloc float[n];
        var actual = stackalloc float[n];
        Fill(x, n, random, 4f);
        Fill(scale, n, random, 0.5f);
        for (var i = 0; i < n; i++) expected[i] = actual[i] = x[i];
        Ops.ZeroCenteredRms(expected, scale, n, expected);
        Quant.FakeA8(expected, n);
        Ops.CenteredRmsFakeA8(actual, scale, n, actual);
        ExpectBits(expected, actual, n);
    }

    [Fact]
    public void GateFakeA8MatchesSigmoidThenFake()
    {
        const int n = 768;
        var random = new Random(19);
        var x = stackalloc float[n];
        var gate = stackalloc float[n];
        var expected = stackalloc float[n];
        var actual = stackalloc float[n];
        Fill(x, n, random, 4f);
        Fill(gate, n, random, 4f);
        for (var i = 0; i < n; i++) expected[i] = actual[i] = x[i];
        Ops.MultiplyBySigmoid(expected, gate, n);
        Quant.FakeA8(expected, n);
        for (var i = 0; i < n; i++) actual[i] = x[i];
        Ops.GateFakeA8(actual, gate, n);
        ExpectBits(expected, actual, n);
    }

    [Fact]
    public void CombineDiff4MatchesSubtractThenCombine()
    {
        const int dim = 768;
        var random = new Random(23);
        var s = stackalloc float[4 * dim];
        var x = stackalloc float[dim];
        var u = stackalloc float[dim];
        var expected = stackalloc float[dim];
        var actual = stackalloc float[dim];
        var y = stackalloc float[dim];
        Fill(s, 4 * dim, random, 2f);
        Fill(x, dim, random, 2f);
        Fill(u, dim, random, 2f);
        Ops.Subtract(x, u, dim, y);
        Ops.Combine4(s, dim, 0.3f, -0.7f, 1.1f, 0.1f, y, 0.9f, expected);
        Ops.CombineDiff4(s, dim, 0.3f, -0.7f, 1.1f, 0.1f, x, u, 0.9f, actual);
        ExpectBits(expected, actual, dim);
    }

    [Fact]
    public void PostNormAddMatchesNormThenAddScaled()
    {
        const int n = 768;
        var random = new Random(29);
        var residual = stackalloc float[n];
        var x = stackalloc float[n];
        var scale = stackalloc float[n];
        var expected = stackalloc float[n];
        var normalized = stackalloc float[n];
        Fill(residual, n, random, 2f);
        Fill(x, n, random, 4f);
        Fill(scale, n, random, 0.5f);
        for (var i = 0; i < n; i++) expected[i] = residual[i];
        Ops.ZeroCenteredRms(x, scale, n, normalized);
        Ops.AddScaled(expected, normalized, 0.8f, n);
        Ops.PostNormAdd(residual, x, scale, 0.8f, n);
        ExpectBits(expected, residual, n);
    }

    [Fact]
    public void Sinkhorn4x4MatchesScalarNormalize()
    {
        var random = new Random(31);
        var logits = stackalloc float[16];
        var expected = stackalloc float[16];
        var actual = stackalloc float[16];
        for (var i = 0; i < 16; i++) logits[i] = ((float)random.NextDouble() - 0.5f) * 6f;
        Sinkhorn.Normalize(logits, expected);
        Ops.Sinkhorn4x4(logits, actual);
        ExpectBits(expected, actual, 16);
    }
}

#if NEEDLE_SIMD
public sealed unsafe class Avx512OpsTests
{
    const int Guard = 64;

    static bool Supported => System.Runtime.Intrinsics.X86.Avx512F.IsSupported && System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated;

    static float* Poisoned(int n, Random random)
    {
        var p = (float*)Mem.Alloc((nuint)(n + Guard) * sizeof(float));
        for (var i = 0; i < n; i++) p[i] = (float)(random.NextDouble() * 2 - 1);
        for (var i = n; i < n + Guard; i++) p[i] = float.NaN;
        return p;
    }

    static void AssertTailUntouched(float* p, int n)
    {
        for (var i = n; i < n + Guard; i++) Assert.True(float.IsNaN(p[i]), $"wrote past n={n} at {i}");
    }

    public static TheoryData<int> Lengths => new() { 16, 24, 32, 48, 64, 80, 96, 112, 768, 784 };

    [Theory]
    [MemberData(nameof(Lengths))]
    public void ReductionsAndElementwiseOpsStayInsideTheirLength(int n)
    {
        if (!Supported) return;
        var random = new Random(n);
        var a = Poisoned(n, random);
        var b = Poisoned(n, random);
        var destination = Poisoned(n, random);
        var other = Poisoned(n, random);
        try
        {
            double squares = 0, dot = 0;
            for (var i = 0; i < n; i++) { squares += (double)a[i] * a[i]; dot += (double)a[i] * b[i]; }
            Assert.InRange(OpsAvx512.SumOfSquares(a, n), squares - 1e-4, squares + 1e-4);
            Assert.InRange(OpsAvx512.Dot(a, b, n), dot - 1e-4, dot + 1e-4);

            var inverse = 1 / Math.Sqrt(squares / n + 1e-6);
            OpsAvx512.RmsUnit(a, n, destination);
            for (var i = 0; i < n; i++) Assert.InRange(destination[i], a[i] * inverse - 1e-5, a[i] * inverse + 1e-5);
            AssertTailUntouched(destination, n);

            OpsAvx512.Subtract(a, b, n, destination);
            for (var i = 0; i < n; i++) Assert.Equal(a[i] - b[i], destination[i]);
            AssertTailUntouched(destination, n);

            for (var i = 0; i < n; i++) other[i] = a[i];
            OpsAvx512.AddScaled(other, b, 0.5f, n);
            for (var i = 0; i < n; i++) Assert.InRange(other[i], a[i] + 0.5 * b[i] - 1e-6, a[i] + 0.5 * b[i] + 1e-6);
            AssertTailUntouched(other, n);

            for (var i = 0; i < n; i++) destination[i] = a[i];
            OpsAvx512.Silu(destination, n);
            for (var i = 0; i < n; i++) Assert.InRange(destination[i], a[i] / (1 + Math.Exp(-a[i])) - 1e-3, a[i] / (1 + Math.Exp(-a[i])) + 1e-3);
            AssertTailUntouched(destination, n);
        }
        finally
        {
            Mem.Free(a);
            Mem.Free(b);
            Mem.Free(destination);
            Mem.Free(other);
        }
    }
}
#endif

internal static class ForcedAvx2GroupedAttentionProbe
{
    const string Variable = "NEEDLE_FORCED_AVX2_ATTENTION_PROBE";
    const string Receipt = "forced-avx2-grouped-attention ";

#pragma warning disable CA2255
    [ModuleInitializer]
    internal static void Run()
#pragma warning restore CA2255
    {
        var mode = Environment.GetEnvironmentVariable(Variable);
        if (mode != null) RunProbe(mode);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void RunProbe(string mode)
    {
        bool forced = mode is "forced" or "forced-masked";
        bool masked = mode is "masked" or "forced-masked";
        if (mode is not ("auto" or "masked" or "forced-masked" or "forced"))
            throw new InvalidOperationException("Unknown grouped attention probe mode.");
        if (Environment.GetEnvironmentVariable("NEEDLE_TIER") != (forced ? "avx2" : null)
            || Environment.GetEnvironmentVariable("NEEDLE_NOVNNI") != (masked ? "1" : null)
            || Environment.GetEnvironmentVariable("NEEDLE_SCALAR") != null
            || Environment.GetEnvironmentVariable("NEEDLE_FORCE_BURST") != null)
            throw new InvalidOperationException("Grouped attention probe environment mismatch.");
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 || !AvxVnni.IsSupported
            || !Tiers.HasAvx || !Simd.UseAvx || !Kernels.Dispatch.IsEmpty)
            throw new InvalidOperationException("Grouped attention probe requires actual direct x64 VEX-VNNI and AVX2.");

        new AttentionTileTests(new ProbeOutput()).TileMatchesScalarReference(2, 6, 13, 32, true);
        var selector = typeof(Attention).GetField("UseVnni", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
        if (selector?.GetValue(null) is not bool selected)
            throw new InvalidOperationException("The actual grouped attention selector was not observed.");
        Console.Out.WriteLine(Line(mode, Tiers.Active, selected, ProductHash()));
        Console.Out.Flush();
        Environment.Exit(0);
    }

    static string ProductHash() => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(Attention).Assembly.Location)));

    static string Line(string mode, CpuTier tier, bool selected, string hash) =>
        $"{Receipt}mode={mode} arch=X64 active={tier} vex=True avx2=True fma=True sse41=True direct=True groupVnni={selected} ordinary=pass product={hash}";

    internal static void Verify(ITestOutputHelper output)
    {
        Assert.True(AvxVnni.IsSupported && Tiers.HasAvx);
        var host = Environment.ProcessPath is { } path && Path.GetFileNameWithoutExtension(path) == "dotnet"
            ? path : Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet";
        var assembly = typeof(ForcedAvx2GroupedAttentionProbe).Assembly.Location;
        var stem = Path.Combine(Path.GetDirectoryName(assembly)!, Path.GetFileNameWithoutExtension(assembly));
        var hash = ProductHash();

        foreach (var mode in new[] { "auto", "masked", "forced-masked", "forced" })
        {
            var start = new ProcessStartInfo(host) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (var arg in new[] { "exec", "--runtimeconfig", stem + ".runtimeconfig.json", "--depsfile", stem + ".deps.json", assembly })
                start.ArgumentList.Add(arg);
            start.Environment[Variable] = mode;
            foreach (var variable in new[] { "NEEDLE_TIER", "NEEDLE_SCALAR", "NEEDLE_NOVNNI", "NEEDLE_FORCE_BURST" })
                start.Environment.Remove(variable);
            if (mode is "forced" or "forced-masked") start.Environment["NEEDLE_TIER"] = "avx2";
            if (mode is "masked" or "forced-masked") start.Environment["NEEDLE_NOVNNI"] = "1";

            using var process = Process.Start(start)!;
            var errorTask = process.StandardError.ReadToEndAsync();
            var outputTask = process.StandardOutput.ReadToEndAsync();
            if (!process.WaitForExit(30_000))
            {
                try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                throw new Xunit.Sdk.XunitException($"Grouped attention probe {mode} hung.");
            }
            Assert.True(process.ExitCode == 0, $"Grouped attention probe {mode} exited {process.ExitCode}: {errorTask.Result}\n{outputTask.Result}");
            var line = Assert.Single(outputTask.Result.Split('\n', StringSplitOptions.RemoveEmptyEntries)
                .Select(s => s.Trim()), s => s.StartsWith(Receipt, StringComparison.Ordinal));
            output.WriteLine(line);
            if (mode == "auto")
                Assert.Contains(line, new[] { CpuTier.AvxVnni, CpuTier.AvxVnniInt8, CpuTier.Avx512Vnni }
                    .Select(tier => Line(mode, tier, true, hash)));
            else
                Assert.Equal(Line(mode, CpuTier.Avx2, false, hash), line);
        }
    }

    sealed class ProbeOutput : ITestOutputHelper
    {
        public void WriteLine(string message) => Console.WriteLine(message);
        public void WriteLine(string format, params object[] args) => Console.WriteLine(format, args);
    }
}

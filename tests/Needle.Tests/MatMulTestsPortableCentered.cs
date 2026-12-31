using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Xunit;

namespace Needle.Tests;

public sealed unsafe class MatMulTestsPortableCentered : IDisposable
{
    const int Guard = 8;
    const float Sentinel = 12345f;
    readonly List<nint> allocations = new();

    public static IEnumerable<object[]> Shapes()
    {
        foreach (var (modelBits, matrixBits) in new[] { (4, 4), (2, 4), (2, 2) })
            foreach (var (rows, cols, tokens) in new[]
            {
                (5, 128, 2), (13, 384, 3), (97, 768, 4), (37, 768, 5),
                (97, 768, 6), (13, 1152, 7), (97, 768, 8), (129, 768, 18),
                (575, 768, 1), (576, 768, 1), (577, 768, 1), (1025, 128, 1),
            })
                yield return new object[] { modelBits, matrixBits, rows, cols, tokens };
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void PortableRowsAndReusedTablesMatchTheModelArithmetic(int modelBits, int bits, int rows, int cols, int tokens)
    {
        var w = Weights(rows, cols, bits);
        var a = Prepared(tokens, cols, bits, modelBits == 4);
        var ldy = rows + 3;
        var size = tokens * ldy + 2 * Guard;
        var expected = Alloc<float>(size);
        var actual = Alloc<float>(size);
        var tables = Alloc<int>(PortableLut.TableInts(w.Groups, bits));
        foreach (var (start, end) in new[] { (0, rows), (1, rows), (0, rows / 2), (rows - 1, rows), (rows, rows) })
        {
            Fill(expected, size);
            Scalar.MatMulRows(w, a, tokens, expected + Guard, ldy, start, end);
            if (start == 0 && end == rows)
            {
                var correct = modelBits == 4 ? 0x413504f3 : 0x413504c0;
                Assert.Equal(correct, BitConverter.SingleToInt32Bits(expected[Guard]));
            }

            Fill(actual, size);
            PortableMatMul.MatMulRows(w, a, tokens, actual + Guard, ldy, start, end);
            Same(expected, actual, size, $"direct {modelBits}/{bits} T{tokens} {start}..{end}");

            Fill(actual, size);
            PortableLut.MatMulRows(w, a, tokens, actual + Guard, ldy, start, end);
            Same(expected, actual, size, $"dispatch {modelBits}/{bits} T{tokens} {start}..{end}");

            Fill(actual, size);
            for (var token = 0; token < tokens; token++)
            {
                PortableLut.BuildTables(w, a, token, tables);
                PortableLut.MatMulRowsWithTables(w, a, token, tables, actual + Guard, ldy, start, end);
            }
            Same(expected, actual, size, $"tables {modelBits}/{bits} T{tokens} {start}..{end}");

#if NEEDLE_PORTABLE_TEST_HOST
            Fill(actual, size);
            Quant.MatMulRows(w, a, tokens, actual + Guard, ldy, start, end);
            Same(expected, actual, size, $"installed portable provider {modelBits}/{bits} T{tokens} {start}..{end}");
#endif
        }
    }

    [Theory]
    [InlineData(4, 4, 1)]
    [InlineData(4, 4, 2)]
    [InlineData(4, 4, 3)]
    [InlineData(4, 4, 4)]
    [InlineData(4, 4, 5)]
    [InlineData(4, 4, 6)]
    [InlineData(4, 4, 7)]
    [InlineData(4, 4, 8)]
    [InlineData(2, 4, 4)]
    [InlineData(2, 2, 4)]
    public void IdenticalRowsDoNotChangeAcrossQuadAndTailWindows(int modelBits, int bits, int tokens)
    {
        const int rows = 4, cols = 768, ldy = 9;
        var w = Weights(rows, cols, bits);
        for (var row = 1; row < rows; row++)
        {
            new ReadOnlySpan<byte>(w.Indices, w.RowBytes).CopyTo(new Span<byte>(w.Indices + row * w.RowBytes, w.RowBytes));
            new ReadOnlySpan<ushort>(w.Norms, w.Groups).CopyTo(new Span<ushort>(w.Norms + row * w.Groups, w.Groups));
        }
        var a = Prepared(tokens, cols, bits, modelBits == 4);
        var size = tokens * ldy + 2 * Guard;
        var quad = Alloc<float>(size);
        var singles = Alloc<float>(size);
        Fill(quad, size);
        Fill(singles, size);
        PortableLut.MatMulRows(w, a, tokens, quad + Guard, ldy, 0, rows);
        for (var row = 0; row < rows; row++)
            PortableLut.MatMulRows(w, a, tokens, singles + Guard, ldy, row, row + 1);
        Same(singles, quad, size, $"quad/tail {modelBits}/{bits} T{tokens}");
        var correct = modelBits == 4 ? 0x413504f3 : 0x413504c0;
        Assert.Equal(correct, BitConverter.SingleToInt32Bits(quad[Guard]));
    }

    public static IEnumerable<object[]> CancellationCases()
    {
        foreach (var tokens in new[] { 1, 2, 3, 4, 5, 6, 7, 8 })
        {
            for (var route = 0; route < 3; route++)
                yield return new object[] { true, tokens, route };
#if NEEDLE_PORTABLE_TEST_HOST
            yield return new object[] { true, tokens, 3 };
#endif
        }
        foreach (var tokens in new[] { 1, 4, 8 })
        {
            for (var route = 0; route < 3; route++)
                yield return new object[] { false, tokens, route };
#if NEEDLE_PORTABLE_TEST_HOST
            yield return new object[] { false, tokens, 3 };
#endif
        }
    }

    [Theory]
    [MemberData(nameof(CancellationCases))]
    public void OppositeGroupsCancelBeforeScalingOnlyForTheFourBitModel(bool fourBitModel, int tokens, int route)
    {
        const int rows = 576, cols = 768, ldy = rows + 3;
        var w = Weights(rows, cols, 4);
        var codes = new byte[] { 0x99, 0x99, 0x77, 0x77, 0x77, 0x99 };
        for (var row = 0; row < rows; row++)
            for (var g = 0; g < w.Groups; g++)
            {
                new Span<byte>(w.Indices + row * w.RowBytes + g * 64, 64).Fill(codes[g]);
                w.Norms[row * w.Groups + g] = 0x4400;
            }
        var a = Prepared(tokens, cols, 4, fourBitModel, constantAllGroups: true);
        var size = tokens * ldy + 2 * Guard;
        var expected = Alloc<float>(size);
        var actual = Alloc<float>(size);
        Fill(expected, size);
        Fill(actual, size);
        Scalar.MatMulRows(w, a, tokens, expected + Guard, ldy, 0, rows);
        var bits = fourBitModel ? 0 : unchecked((int)0xbb000000);
        for (var token = 0; token < tokens; token++)
            for (var row = 0; row < rows; row++)
                Assert.Equal(bits, BitConverter.SingleToInt32Bits(expected[Guard + token * ldy + row]));
        switch (route)
        {
            case 0:
                PortableMatMul.MatMulRows(w, a, tokens, actual + Guard, ldy, 0, rows);
                break;
            case 1:
                PortableLut.MatMulRows(w, a, tokens, actual + Guard, ldy, 0, rows);
                break;
            case 2:
                var tables = Alloc<int>(PortableLut.TableInts(w.Groups, 4));
                for (var token = 0; token < tokens; token++)
                {
                    PortableLut.BuildTables(w, a, token, tables);
                    PortableLut.MatMulRowsWithTables(w, a, token, tables, actual + Guard, ldy, 0, rows);
                }
                break;
#if NEEDLE_PORTABLE_TEST_HOST
            case 3:
                Quant.MatMulRows(w, a, tokens, actual + Guard, ldy, 0, rows);
                break;
#endif
            default:
                throw new ArgumentOutOfRangeException(nameof(route));
        }
        Same(expected, actual, size, $"six-group cancellation model4={fourBitModel} T{tokens} route{route}");
    }

    [Fact]
    public void ProjectionRangeCancellationDoesNotEscapeTheCenteredPolicy()
    {
        const int rows = 320, cols = 3072, tokens = 4, ldy = rows + 5;
        var w = Weights(rows, cols, 4, peakThree: true);
        const string order = "+++++++-+---+-+---+-+---";
        Assert.Equal(w.Groups, order.Length);
        for (var row = 0; row < rows; row++)
            for (var g = 0; g < w.Groups; g++)
            {
                new Span<byte>(w.Indices + row * w.RowBytes + g * 64, 64).Fill(order[g] == '+' ? (byte)0x99 : (byte)0x77);
                w.Norms[row * w.Groups + g] = 0x4000;
            }
        var a = Prepared(tokens, cols, 4, true, constantAllGroups: true, amplitude: 2f);
        var size = tokens * ldy + 2 * Guard;
        var expected = Alloc<float>(size);
        var actual = Alloc<float>(size);
        Fill(expected, size);
        Fill(actual, size);
        Scalar.MatMulRows(w, a, tokens, expected + Guard, ldy, 0, rows);
        for (var t = 0; t < tokens; t++)
            for (var row = 0; row < rows; row++) Assert.Equal(0, BitConverter.SingleToInt32Bits(expected[Guard + t * ldy + row]));
#if NEEDLE_PORTABLE_TEST_HOST
        Quant.MatMulRows(w, a, tokens, actual + Guard, ldy, 0, rows);
#else
        PortableLut.MatMulRows(w, a, tokens, actual + Guard, ldy, 0, rows);
#endif
        Same(expected, actual, size, "320x3072 projection-range cancellation");
    }

#if NEEDLE_PORTABLE_TEST_HOST
    [Theory]
    [InlineData(4, 4, 1, false)]
    [InlineData(4, 4, 6, false)]
    [InlineData(4, 4, 8, false)]
    [InlineData(4, 4, 8, true)]
    [InlineData(2, 4, 6, false)]
    [InlineData(2, 2, 8, false)]
    public void ActualPortableBatchKeepsEighteenTokenChunkAndShardParity(int modelBits, int bits, int threads, bool small)
    {
        EnsurePortable();
        const int tokens = 18, cols = 768;
        var a = Prepared(tokens, cols, bits, modelBits == 4);
        var valuesBefore = new ReadOnlySpan<sbyte>(a.Values, tokens * cols).ToArray();
        var scalesBefore = new ReadOnlySpan<float>(a.Scales, tokens * a.Stride).ToArray();
        var offsetsBefore = new ReadOnlySpan<float>(a.Offsets, tokens * a.Stride).ToArray();
        var rows = small ? new[] { 1, 3, 5, 7 } : new[] { 97, 65, 33, 129 };
        var matrix = new Cq[4];
        var stride = new int[4];
        var size = new int[4];
        var expected = new nint[4];
        var actual = new nint[4];
        for (var j = 0; j < 4; j++)
        {
            matrix[j] = Weights(rows[j], cols, bits);
            stride[j] = rows[j] + j + 3;
            size[j] = tokens * stride[j] + 2 * Guard;
            expected[j] = (nint)Alloc<float>(size[j]);
            actual[j] = (nint)Alloc<float>(size[j]);
            Fill((float*)expected[j], size[j]);
            for (var token = 0; token < tokens; token++)
                Scalar.MatMulRows(matrix[j], a.Slice(token), 1,
                    (float*)expected[j] + Guard + token * stride[j], stride[j], 0, rows[j]);
        }
        using var pool = new Pool(ThreadPolicy.Default.WithThreads(threads).WithPlacement(CorePlacement.Any), sampleSystemIdle: false);
        Assert.Equal(threads, pool.Members);
        foreach (var chunk in new[] { 1, 5, 7, 64, 256 })
            foreach (var steal in new[] { false, true })
            {
                for (var j = 0; j < 4; j++) Fill((float*)actual[j], size[j]);
                for (var start = 0; start < tokens; start += chunk)
                {
                    var batch = new MatMulBatch(a.Slice(start), Math.Min(chunk, tokens - start));
                    for (var j = 0; j < 4; j++)
                        batch.Add(matrix[j], (float*)actual[j] + Guard + start * stride[j], stride[j]);
                    if (!steal) MatMulBatch.Run(pool, &batch);
                    else
                    {
                        var job = new StealJob { Batch = batch, Members = pool.Members };
                        pool.Run(&StealWorker, &job, pool.Members);
                    }
                }
                for (var j = 0; j < 4; j++)
                    Same((float*)expected[j], (float*)actual[j], size[j], $"batch {modelBits}/{bits} chunk{chunk} members{threads} steal{steal} small{small} projection{j}");
            }
        Assert.True(valuesBefore.AsSpan().SequenceEqual(new ReadOnlySpan<sbyte>(a.Values, tokens * cols)));
        for (var i = 0; i < scalesBefore.Length; i++)
        {
            Assert.Equal(BitConverter.SingleToInt32Bits(scalesBefore[i]), BitConverter.SingleToInt32Bits(a.Scales[i]));
            Assert.Equal(BitConverter.SingleToInt32Bits(offsetsBefore[i]), BitConverter.SingleToInt32Bits(a.Offsets[i]));
        }
    }

    struct StealJob
    {
        public MatMulBatch Batch;
        public int Cursor, Members;
    }

    static void StealWorker(void* context, int member)
    {
        var job = (StealJob*)context;
        MatMulBatch.RunSteal(&job->Batch, &job->Cursor, member, job->Members);
    }

    static void EnsurePortable()
    {
        Kernels.EnsureDefault();
        Assert.Equal("portable", Kernels.Provider);
        Assert.NotEqual(0, Kernels.Dispatch.MatMulRows);
        Assert.False(Simd.Enabled);
    }
#endif

    Cq Weights(int rows, int cols, int bits, bool peakThree = false)
    {
        var levels = bits == 4
            ? new float[] { -63, -48, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 63 }
            : new float[] { -63, -1, 1, 63 };
        if (peakThree)
        {
            Assert.Equal(4, bits);
            for (var i = 0; i < levels.Length; i++) levels[i] *= 3f / 63f;
        }
        var book = Alloc<Codebook>(1);
        fixed (float* p = levels) Codebook.Fill(book, p, levels.Length);
        Assert.Equal(peakThree ? 0x3d430c31 : 0x3f800000, BitConverter.SingleToInt32Bits(book->ByteScale));
        Assert.Equal((byte)64, book->Bytes[bits == 4 ? 9 : 2]);
        var parentRows = rows + 3;
        var rowBytes = cols * bits / 8;
        var groups = cols / Cq.GroupSize;
        var indices = Alloc<byte>(parentRows * rowBytes);
        var norms = Alloc<ushort>(parentRows * groups);
        var random = new Random(31 * rows + 7 * cols + bits);
        for (var i = 0; i < parentRows * rowBytes; i++) indices[i] = (byte)random.Next(256);
        for (var i = 0; i < parentRows * groups; i++)
            norms[i] = BitConverter.HalfToUInt16Bits((Half)(i % 13 == 0 ? 0f : 0.25f * (1 + i % 7)));
        var parent = new Cq(indices, norms, book, parentRows, cols, bits);
        var w = parent.Slice(3, rows);
        new Span<byte>(w.Indices, w.RowBytes).Fill(bits == 4 ? (byte)0x99 : (byte)0xaa);
        new Span<ushort>(w.Norms, w.Groups).Fill(0x3c00);
        return w;
    }

    Activations Prepared(int tokens, int cols, int bits, bool fourBitModel, bool constantAllGroups = false, float amplitude = 1f)
    {
        var groups = cols / Cq.GroupSize;
        var stride = (groups + 7) & ~7;
        var a = new Activations(Alloc<sbyte>(tokens * cols), Alloc<float>(tokens * stride),
            Alloc<float>(tokens * stride), cols, fourBitModel);
        var input = Alloc<float>(tokens * cols);
        var random = new Random(127 + tokens + cols);
        if (constantAllGroups) new Span<float>(input, tokens * cols).Fill(amplitude);
        else
        {
            new Span<float>(input, Cq.GroupSize).Fill(1f);
            for (var i = cols; i < tokens * cols; i++) input[i] = (float)(random.NextDouble() - 0.5) * (1 + i % 7);
        }
#if NEEDLE_PORTABLE_TEST_HOST
        EnsurePortable();
        Quant.Prepare(input, tokens, cols, bits, a);
#else
        var rotated = stackalloc float[Cq.GroupSize];
        var q = stackalloc sbyte[Cq.GroupSize];
        for (var token = 0; token < tokens; token++)
            for (var g = 0; g < groups; g++)
            {
                var slot = token * stride + g;
                Scalar.Hadamard(input + token * cols + g * Cq.GroupSize, rotated);
                a.Scales[slot] = Scalar.QuantizeInt8(rotated, Cq.GroupSize, q);
                Scalar.Planes(q, bits, a.Values + token * cols + g * Cq.GroupSize, out var sum);
                a.Offsets[slot] = Codebook.Bias * (float)sum;
            }
#endif
        Assert.Equal(amplitude == 2f ? 0x3e3671d7 : 0x3db671d7, BitConverter.SingleToInt32Bits(a.Scales[0]));
        Assert.Equal((sbyte)127, a.Values[0]);
        for (var i = 1; i < Cq.GroupSize; i++) Assert.Equal((sbyte)0, a.Values[i]);
        Assert.Equal(8001f, a.Offsets[0]);
        if (constantAllGroups)
            for (var token = 0; token < tokens; token++)
                for (var g = 0; g < groups; g++)
                {
                    var slot = token * stride + g;
                    Assert.Equal(amplitude == 2f ? 0x3e3671d7 : 0x3db671d7, BitConverter.SingleToInt32Bits(a.Scales[slot]));
                    Assert.Equal(8001f, a.Offsets[slot]);
                    var at = token * cols + g * Cq.GroupSize;
                    Assert.Equal((sbyte)127, a.Values[at]);
                    for (var j = 1; j < Cq.GroupSize; j++) Assert.Equal((sbyte)0, a.Values[at + j]);
                }
        for (var token = 0; token < tokens; token++)
            for (var g = groups; g < stride; g++)
            {
                Assert.Equal(0, BitConverter.SingleToInt32Bits(a.Scales[token * stride + g]));
                Assert.Equal(0, BitConverter.SingleToInt32Bits(a.Offsets[token * stride + g]));
            }
        return a;
    }

    T* Alloc<T>(int count) where T : unmanaged
    {
        var bytes = ((nuint)(count * sizeof(T)) + 63) & ~(nuint)63;
        var p = (T*)NativeMemory.AlignedAlloc(bytes, 64);
        if (p == null) throw new OutOfMemoryException();
        allocations.Add((nint)p);
        new Span<byte>(p, (int)bytes).Clear();
        return p;
    }

    static void Fill(float* p, int size) => new Span<float>(p, size).Fill(Sentinel);

    static void Same(float* expected, float* actual, int size, string label)
    {
        for (var i = 0; i < size; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"{label} slot {i}: {expected[i]:R} vs {actual[i]:R}");
    }

    public void Dispose()
    {
        foreach (var p in allocations) NativeMemory.AlignedFree((void*)p);
    }
}

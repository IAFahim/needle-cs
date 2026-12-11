using System;
using System.Buffers.Binary;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Needle.Tests;

public sealed class ProjectionWidthTests
{
    const int HeaderBytes = 196;
    const int RecordBytes = 44;
    const int GroupSize = 128;
    const byte CqDtype = 3;
    const int FirstQueryProjection = 2;

    readonly record struct TensorRecord(int At, byte Dtype, int Rows, int Cols, long Offset, long Bytes, int Bits);

    static byte[] ShippedModelBytes()
    {
        Assert.True(File.Exists(Assets.Model), $"missing {Assets.Model}; run tools/fetch.sh");
        return File.ReadAllBytes(Assets.Model);
    }

    static int TensorCount(byte[] archive) => (int)BinaryPrimitives.ReadUInt32LittleEndian(archive.AsSpan(4));

    static int CodebookEntries(byte[] archive) => (int)BinaryPrimitives.ReadUInt32LittleEndian(archive.AsSpan(8));

    static TensorRecord ReadRecord(byte[] archive, int index)
    {
        var at = HeaderBytes + CodebookEntries(archive) * 4 + index * RecordBytes;
        var span = archive.AsSpan(at);
        return new TensorRecord(
            at,
            span[0],
            (int)BinaryPrimitives.ReadUInt32LittleEndian(span[4..]),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(span[8..]),
            (long)BinaryPrimitives.ReadUInt64LittleEndian(span[20..]),
            (long)BinaryPrimitives.ReadUInt64LittleEndian(span[28..]),
            (int)BinaryPrimitives.ReadUInt32LittleEndian(span[40..]));
    }

    static float CodebookLevel(byte[] archive, int entry) =>
        BinaryPrimitives.ReadSingleLittleEndian(archive.AsSpan(HeaderBytes + entry * 4));

    static int[] NearestFourBitCodeForEachTwoBitCode(byte[] archive)
    {
        const int twoBitFirst = 0;
        const int fourBitFirst = 12;
        var nearest = new int[4];
        for (var twoBitCode = 0; twoBitCode < 4; twoBitCode++)
        {
            var target = CodebookLevel(archive, twoBitFirst + twoBitCode);
            var best = 0;
            for (var fourBitCode = 1; fourBitCode < 16; fourBitCode++)
                if (MathF.Abs(CodebookLevel(archive, fourBitFirst + fourBitCode) - target) < MathF.Abs(CodebookLevel(archive, fourBitFirst + best) - target))
                    best = fourBitCode;
            nearest[twoBitCode] = best;
        }
        return nearest;
    }

    static void ReencodeTwoBitMatrixAtFourBits(byte[] archive, TensorRecord record, int[] nearest, Span<byte> destination)
    {
        var twoBitLevels = new float[4];
        var fourBitLevels = new float[16];
        for (var code = 0; code < 4; code++) twoBitLevels[code] = CodebookLevel(archive, code);
        for (var code = 0; code < 16; code++) fourBitLevels[code] = CodebookLevel(archive, 12 + code);
        var groups = record.Cols / GroupSize;
        var source = archive.AsSpan((int)record.Offset);
        var sourceNorms = source[(record.Rows * record.Cols / 4)..];
        var destinationNorms = destination[(record.Rows * record.Cols / 2)..];
        for (var row = 0; row < record.Rows; row++)
            for (var group = 0; group < groups; group++)
            {
                var agreement = 0f;
                var fourBitEnergy = 0f;
                for (var i = 0; i < GroupSize; i++)
                {
                    var column = group * GroupSize + i;
                    var twoBitCode = source[(row * record.Cols + column) / 4] >> (column % 4 * 2) & 3;
                    var fourBitCode = nearest[twoBitCode];
                    var packedAt = (row * record.Cols + column) / 2;
                    destination[packedAt] |= (byte)(fourBitCode << (column % 2 * 4));
                    agreement += twoBitLevels[twoBitCode] * fourBitLevels[fourBitCode];
                    fourBitEnergy += fourBitLevels[fourBitCode] * fourBitLevels[fourBitCode];
                }
                var normAt = (row * groups + group) * 2;
                var twoBitNorm = (float)BinaryPrimitives.ReadHalfLittleEndian(sourceNorms[normAt..]);
                BinaryPrimitives.WriteHalfLittleEndian(destinationNorms[normAt..], (Half)(twoBitNorm * agreement / fourBitEnergy));
            }
    }

    static byte[] ShippedModelWithEveryTwoBitMatrixAtFourBits() => ShippedModelWithTwoBitMatricesAtFourBits(_ => true);

    static byte[] ShippedModelWithTwoBitMatricesAtFourBits(Func<int, bool> widenRecord)
    {
        var shipped = ShippedModelBytes();
        var count = TensorCount(shipped);
        var nearest = NearestFourBitCodeForEachTwoBitCode(shipped);
        var firstData = ReadRecord(shipped, 0).Offset;
        long size = firstData;
        for (var i = 0; i < count; i++)
        {
            var record = ReadRecord(shipped, i);
            size += (record.Dtype == CqDtype && record.Bits == 2 && widenRecord(i) ? record.Bytes + record.Rows * record.Cols / 4 : record.Bytes) + 63 & ~63L;
        }
        var widened = new byte[size];
        shipped.AsSpan(0, (int)firstData).CopyTo(widened);
        var cursor = firstData;
        for (var i = 0; i < count; i++)
        {
            var record = ReadRecord(shipped, i);
            var reencode = record.Dtype == CqDtype && record.Bits == 2 && widenRecord(i);
            var bytes = reencode ? record.Bytes + record.Rows * record.Cols / 4 : record.Bytes;
            var destination = widened.AsSpan((int)cursor, (int)bytes);
            if (reencode) ReencodeTwoBitMatrixAtFourBits(shipped, record, nearest, destination);
            else shipped.AsSpan((int)record.Offset, (int)record.Bytes).CopyTo(destination);
            BinaryPrimitives.WriteUInt64LittleEndian(widened.AsSpan(record.At + 20), (ulong)cursor);
            BinaryPrimitives.WriteUInt64LittleEndian(widened.AsSpan(record.At + 28), (ulong)bytes);
            if (reencode) BinaryPrimitives.WriteUInt32LittleEndian(widened.AsSpan(record.At + 40), 4);
            cursor += bytes + 63 & ~63L;
        }
        return widened;
    }

    static FunctionCall OnlyCall(Model model, string query)
    {
        using var session = new NeedleSession(model, File.ReadAllText(Assets.Tools));
        var result = session.Complete(query);
        Assert.True(result.Success, result.Error);
        return Assert.Single(result.FunctionCalls);
    }

    [Fact]
    public void FourBitProjectionsGiveTheSameCallsAsTheShippedTwoBitModel()
    {
        using var shipped = Model.FromBytes(ShippedModelBytes());
        using var fourBit = Model.FromBytes(ShippedModelWithEveryTwoBitMatrixAtFourBits());
        Assert.Equal(2, shipped.ProjectionBits);
        Assert.Equal(4, fourBit.ProjectionBits);
        foreach (var query in new[] { "set a timer for 10 minutes", "what's the weather in Paris" })
            Assert.Equal(OnlyCall(shipped, query), OnlyCall(fourBit, query));
    }

    [Fact]
    public void MixedProjectionWidthsAreRejectedWithBothWidthsNamed()
    {
        var archive = ShippedModelWithTwoBitMatricesAtFourBits(record => record == FirstQueryProjection);
        Assert.Equal(4, ReadRecord(archive, FirstQueryProjection).Bits);
        Assert.Equal(2, ReadRecord(archive, FirstQueryProjection + 1).Bits);
        var error = Assert.Throws<NotSupportedException>(() => Model.FromBytes(archive));
        Assert.Contains("mixed projection widths", error.Message);
        Assert.Contains("4-bit and 2-bit", error.Message);
    }

    [Fact]
    public void AWidthFieldLargerThanItsPayloadIsRejectedAsCorrupt()
    {
        var archive = ShippedModelBytes();
        var queryProjection = ReadRecord(archive, FirstQueryProjection);
        Assert.Equal(CqDtype, queryProjection.Dtype);
        Assert.Equal(2, queryProjection.Bits);
        BinaryPrimitives.WriteUInt32LittleEndian(archive.AsSpan(queryProjection.At + 40), 4);
        var error = Assert.Throws<InvalidDataException>(() => Model.FromBytes(archive));
        Assert.Contains($"tensor {FirstQueryProjection} declares {queryProjection.Bytes} bytes", error.Message);
    }

    [Fact]
    public void ATwoBitHyperConnectionMatrixIsRejectedByName()
    {
        var archive = ShippedModelBytes();
        var hyperPre = 1;
        while (ReadRecord(archive, hyperPre).Dtype != CqDtype || ReadRecord(archive, hyperPre).Bits != 4) hyperPre++;
        BinaryPrimitives.WriteUInt32LittleEndian(archive.AsSpan(ReadRecord(archive, hyperPre).At + 40), 2);
        var error = Assert.Throws<NotSupportedException>(() => Model.FromBytes(archive));
        Assert.Contains("unsupported mHC pre width: found 2-bit", error.Message);
    }

    static int PrefixVersionOf(byte[] prefix) => MemoryMarshal.Cast<byte, int>(prefix.AsSpan())[1];

    static byte[] PrefixMarkedAsVersion(byte[] prefix, int version)
    {
        var marked = (byte[])prefix.Clone();
        MemoryMarshal.Cast<byte, int>(marked.AsSpan())[1] = version;
        return marked;
    }

    [Fact]
    public void TwoBitModelsKeepVersionTwoPrefixesAndFourBitModelsRefuseThem()
    {
        var tools = File.ReadAllText(Assets.Tools);
        using var shipped = Model.FromBytes(ShippedModelBytes());
        byte[] shippedPrefix;
        using (var baking = new NeedleSession(shipped, tools)) shippedPrefix = baking.ExportPrimedPrefix();
        Assert.Equal(2, PrefixVersionOf(shippedPrefix));
        using (var restored = new NeedleSession(shipped, tools, shippedPrefix))
            Assert.Equal("set_timer", Assert.Single(restored.Complete("set a timer for 10 minutes").FunctionCalls).Name);

        using var fourBit = Model.FromBytes(ShippedModelWithEveryTwoBitMatrixAtFourBits());
        byte[] fourBitPrefix;
        using (var baking = new NeedleSession(fourBit, tools)) fourBitPrefix = baking.ExportPrimedPrefix();
        Assert.Equal(3, PrefixVersionOf(fourBitPrefix));
        using (var restored = new NeedleSession(fourBit, tools, fourBitPrefix))
            Assert.Equal("set_timer", Assert.Single(restored.Complete("set a timer for 10 minutes").FunctionCalls).Name);
        var error = Assert.Throws<ArgumentException>(() => new NeedleSession(fourBit, tools, PrefixMarkedAsVersion(fourBitPrefix, 2)));
        Assert.Contains("rebake the prefix", error.Message);
    }

    [Fact]
    public unsafe void TheCoarseTeamExportFillsOnlyForItsOwnAbiAndJobSize()
    {
        var decodeJobBytes = Unsafe.SizeOf<EngineCore<NoClock>.DecodeJob>();
        var slots = stackalloc nint[2];
        Net10KernelExports.FillTeamAbi((nint)slots, decodeJobBytes, Kernels.CoarseTeamAbi - 1);
        Assert.Equal(0, slots[0]);
        Net10KernelExports.FillTeamAbi((nint)slots, decodeJobBytes + 8, Kernels.CoarseTeamAbi);
        Assert.Equal(0, slots[0]);
        Net10KernelExports.FillTeamAbi((nint)slots, decodeJobBytes, Kernels.CoarseTeamAbi);
        Assert.NotEqual(0, slots[0]);
        Assert.NotEqual(0, slots[1]);
        Assert.Null(typeof(Net10KernelExports).GetMethod("FillTeam"));
    }
}

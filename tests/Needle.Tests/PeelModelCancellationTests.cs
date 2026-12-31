using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;
using Needle.Experimental.Peel;
using Xunit;

namespace Needle.Tests;

public sealed class PeelModelCancellationTests
{
    static byte[] Varint(ulong value)
    {
        var bytes = new List<byte>();
        while (value >= 128) { bytes.Add((byte)(value | 128)); value >>= 7; }
        bytes.Add((byte)value);
        return bytes.ToArray();
    }

    static byte[] Field(int number, byte[] bytes) => [.. Varint((ulong)(number << 3 | 2)), .. Varint((ulong)bytes.Length), .. bytes];

    static byte[] Model(byte[] values) => Field(7, Field(5,
        [8, .. Varint((ulong)values.Length), 16, 3, .. Field(8, "own"u8.ToArray()), .. Field(9, values)]));

    static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    sealed class ProbeStream : MemoryStream
    {
        readonly CancellationTokenSource? cancellation;
        readonly int cancelOnRead;
        readonly bool cancelAtEofProbe;
        readonly bool cancelAtLengthProbe;
        readonly int maximumReturned;
        readonly long? reportedLength;
        public int ReadCalls { get; private set; }
        public int LengthCalls { get; private set; }
        public int EndProbes { get; private set; }
        public int MaximumRequest { get; private set; }

        public ProbeStream(byte[] bytes, int maximumReturned = int.MaxValue, CancellationTokenSource? cancellation = null,
            int cancelOnRead = 0, bool cancelAtEofProbe = false, long? reportedLength = null, bool cancelAtLengthProbe = false) : base(bytes, writable: false)
        {
            this.maximumReturned = maximumReturned;
            this.cancellation = cancellation;
            this.cancelOnRead = cancelOnRead;
            this.cancelAtEofProbe = cancelAtEofProbe;
            this.cancelAtLengthProbe = cancelAtLengthProbe;
            this.reportedLength = reportedLength;
        }

        public override long Length
        {
            get
            {
                LengthCalls++;
                long length = reportedLength ?? base.Length;
                if (cancelAtLengthProbe) cancellation!.Cancel();
                return length;
            }
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            ReadCalls++;
            MaximumRequest = Math.Max(MaximumRequest, count);
            int n = base.Read(buffer, offset, Math.Min(count, maximumReturned));
            if (ReadCalls == cancelOnRead) cancellation!.Cancel();
            return n;
        }

        public override int ReadByte()
        {
            EndProbes++;
            int value = base.ReadByte();
            if (cancelAtEofProbe) cancellation!.Cancel();
            return value;
        }
    }

    [Fact]
    public void PreCancellationDoesNotInspectTheStreamOrOpenAModel()
    {
        var cancellation = new CancellationToken(true);
        using var stream = new ProbeStream([0]);
        Assert.Equal(cancellation, Assert.Throws<OperationCanceledException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(stream, 1, Hash([0]), cancellation)).CancellationToken);
        Assert.Equal(0, stream.LengthCalls);
        Assert.Equal(0, stream.ReadCalls);
        Assert.Equal(0, stream.EndProbes);
        string absent = Path.Combine(Path.GetTempPath(), "peel-absent-" + Guid.NewGuid().ToString("N"));
        Assert.Equal(cancellation, Assert.Throws<OperationCanceledException>(() =>
            PeelPinnedModelTensors.Open(PeelPinnedGraph.Encoder, absent, cancellation)).CancellationToken);
    }

    [Fact]
    public void CancellationOnLengthProbeDoesNotAllocateTheModelBufferOrRead()
    {
        const int expected = 69_150_050;
        using var cancellation = new CancellationTokenSource();
        using var stream = new ProbeStream([0], cancellation: cancellation, reportedLength: expected, cancelAtLengthProbe: true);
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(cancellation.Token, Assert.Throws<OperationCanceledException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(stream, expected, new string('0', 64), cancellation.Token)).CancellationToken);
        Assert.True(GC.GetAllocatedBytesForCurrentThread() - before < expected);
        Assert.Equal(1, stream.LengthCalls);
        Assert.Equal(0, stream.ReadCalls);
    }

    [Fact]
    public void CancelDuringAPartialReadDoesNotReadOrAuthenticateTheRest()
    {
        byte[] model = Model(new byte[100000]);
        using var cancellation = new CancellationTokenSource();
        using var stream = new ProbeStream(model, maximumReturned: 17, cancellation: cancellation, cancelOnRead: 1);
        Assert.Equal(cancellation.Token, Assert.Throws<OperationCanceledException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(stream, model.Length, new string('0', 64), cancellation.Token)).CancellationToken);
        Assert.Equal(1, stream.ReadCalls);
        Assert.Equal(0, stream.EndProbes);
        Assert.Equal(17L, stream.Position);
        Assert.Equal(65536, stream.MaximumRequest);
    }

    [Fact]
    public void CancellationAtFinalLengthProbeWinsBeforeHashAndParse()
    {
        byte[] model = Model([1, 2, 3]);
        using var cancellation = new CancellationTokenSource();
        using var stream = new ProbeStream(model, cancellation: cancellation, cancelAtEofProbe: true);
        Assert.Equal(cancellation.Token, Assert.Throws<OperationCanceledException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(stream, model.Length, new string('0', 64), cancellation.Token)).CancellationToken);
        Assert.Equal(1, stream.ReadCalls);
        Assert.Equal(1, stream.EndProbes);
    }

    [Fact]
    public void BoundedPartialReadsAuthenticateAndPreserveExactModelBits()
    {
        byte[] values = Enumerable.Range(0, 140003).Select(i => unchecked((byte)(i * 37))).ToArray();
        byte[] model = Model(values);
        using var stream = new ProbeStream(model, maximumReturned: 7111);
        var loaded = PeelPinnedModelTensors.ReadVerifiedStream(stream, model.Length, Hash(model), default);
        var original = PeelPinnedModelTensors.ReadVerified(model, model.Length, Hash(model));
        Assert.Equal(1, loaded.Count);
        Assert.Equal(values, loaded.Require("own", PeelTensorType.Int8, values.Length).Bytes.ToArray());
        Assert.Equal(original.Require("own").Bytes.ToArray(), loaded.Require("own").Bytes.ToArray());
        Assert.Equal((long)model.Length, stream.Position);
        Assert.True(stream.ReadCalls > 2);
        Assert.Equal(65536, stream.MaximumRequest);
        Assert.Equal(1, stream.EndProbes);
    }

    [Fact]
    public void PackedFloatAndIntegerTensorsCrossCopyAndCancellationCheckpointBoundaries()
    {
        const int floatCount = 16385, int8Count = 4097, int64Count = 513;
        uint[] floatPattern = [0, 0x80000000, 0x3f800000, 0xbf800000, 0x7fc12345, 1, 0x80000001];
        byte[] floats = new byte[floatCount * 4];
        for (int i = 0; i < floatCount; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(floats.AsSpan(i * 4, 4), floatPattern[i % floatPattern.Length]);
        byte[] ints8 = Enumerable.Range(0, int8Count).Select(i => unchecked((byte)(i * 37))).ToArray();
        byte[] packed8 = ints8.SelectMany(v => Varint(unchecked((ulong)(long)(sbyte)v))).ToArray();
        ulong[] longPattern = [0, 1, ulong.MaxValue, 0x8000000000000000UL, 0x7fffffffffffffffUL];
        ulong[] longs = Enumerable.Range(0, int64Count).Select(i => longPattern[i % longPattern.Length]).ToArray();
        byte[] ints64 = new byte[int64Count * 8];
        for (int i = 0; i < longs.Length; i++)
            BinaryPrimitives.WriteUInt64LittleEndian(ints64.AsSpan(i * 8, 8), longs[i]);
        byte[] packed64 = longs.SelectMany(Varint).ToArray();
        static byte[] Tensor(byte[] name, int dtype, int count, int field, byte[] data) => Field(5,
            [8, .. Varint((ulong)count), 16, .. Varint((ulong)dtype), .. Field(8, name), .. Field(field, data)]);
        byte[] model = Field(7, [.. Tensor("floats"u8.ToArray(), 1, floatCount, 4, floats),
            .. Tensor("int8s"u8.ToArray(), 3, int8Count, 5, packed8),
            .. Tensor("int64s"u8.ToArray(), 7, int64Count, 7, packed64)]);
        using var stream = new ProbeStream(model, maximumReturned: 7111);
        var loaded = PeelPinnedModelTensors.ReadVerifiedStream(stream, model.Length, Hash(model), default);
        var verifiedMemory = PeelPinnedModelTensors.ReadVerified(model, model.Length, Hash(model));
        Assert.Equal(3, loaded.Count);
        Assert.Equal(floats, loaded.Require("floats", PeelTensorType.Float, floatCount).Bytes.ToArray());
        Assert.Equal(ints8, loaded.Require("int8s", PeelTensorType.Int8, int8Count).Bytes.ToArray());
        Assert.Equal(ints64, loaded.Require("int64s", PeelTensorType.Int64, int64Count).Bytes.ToArray());
        foreach (string name in loaded.Names)
            Assert.Equal(verifiedMemory.Require(name).Bytes.ToArray(), loaded.Require(name).Bytes.ToArray());
        Assert.Equal(65536, stream.MaximumRequest);
        Assert.Equal(1, stream.EndProbes);
    }

    [Fact]
    public void BoundedReadsStillRejectWrongSizeTruncationTrailingDataAndWrongHash()
    {
        byte[] model = Model([1, 2, 3]);
        string hash = Hash(model);
        using var wrongSize = new ProbeStream(model);
        Assert.Contains("unexpected pinned model length", Assert.Throws<InvalidDataException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(wrongSize, model.Length + 1, hash, default)).Message);
        Assert.Equal(0, wrongSize.ReadCalls);
        using var truncated = new ProbeStream(model[..^1], reportedLength: model.Length);
        Assert.Contains("truncated pinned model", Assert.Throws<InvalidDataException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(truncated, model.Length, hash, default)).Message);
        using var trailing = new ProbeStream([.. model, 19], reportedLength: model.Length);
        Assert.Contains("unexpected pinned model length", Assert.Throws<InvalidDataException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(trailing, model.Length, hash, default)).Message);
        Assert.Equal(1, trailing.EndProbes);
        using var wrongHash = new ProbeStream(model);
        Assert.Contains("model SHA-256 mismatch", Assert.Throws<InvalidDataException>(() =>
            PeelPinnedModelTensors.ReadVerifiedStream(wrongHash, model.Length, new string('0', 64), default)).Message);
        Assert.Equal(1, wrongHash.EndProbes);
    }

}

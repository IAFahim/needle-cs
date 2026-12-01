using System;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class ChunkParityTests : IDisposable
{
    readonly Model model;
    readonly ITestOutputHelper output;

    public ChunkParityTests(ITestOutputHelper output)
    {
        this.output = output;
        Assets.Require();
        model = Model.Open(Assets.Model);
    }

    public void Dispose() => model.Dispose();

    [Fact]
    public unsafe void ChunkFeedMatchesSequentialSinglesSingleThreaded()
    {
        var warmup = new int[100];
        for (var i = 0; i < warmup.Length; i++) warmup[i] = 100 + (i % 50);
        var toks = new int[] { 500, 600, 700, 800, 900 };
        for (var n = 1; n <= toks.Length; n++)
        {
            using var chunked = new Engine(model, 2048, 64, 1) { Pooling = true };
            using var sequential = new Engine(model, 2048, 64, 1) { Pooling = true };
            chunked.Feed(warmup, computeLogits: false);
            sequential.Feed(warmup, computeLogits: false);
            var slice = toks[..n];
            chunked.Feed(slice, computeLogits: true);
            foreach (var t in slice) sequential.Feed(new ReadOnlySpan<int>(&t, 1), computeLogits: true);
            Assert.True(chunked.Logits.ToArray().AsSpan().SequenceEqual(sequential.Logits.ToArray()), $"T={n}: chunk logits differ from sequential singles");
        }
        output.WriteLine("single-threaded T=1..5 chunk logits bit-identical to sequential singles");
    }

    [Fact]
    public unsafe void PooledConfidenceIsBitIdenticalAtEveryThreadCountAndChunk()
    {
        var ids = new int[90];
        for (var i = 0; i < ids.Length; i++) ids[i] = 100 + (i * 37 % 400);
        float[] reference = null!;
        foreach (var (threads, chunk) in new[] { (1, 64), (2, 64), (3, 7), (4, 64), (4, 5), (6, 16) })
        {
            using var engine = new Engine(model, 512, chunk, threads) { Pooling = true };
            engine.Feed(ids.AsSpan(0, 80), computeLogits: false);
            for (var t = 80; t < ids.Length; t++) engine.Feed(ids.AsSpan(t, 1));
            var pooled = new float[model.Confidence->Queries * model.Geometry.Dim + 1];
            fixed (float* p = pooled) pooled[^1] = engine.ConfidenceLogit(p);
            if (reference == null) reference = pooled;
            else Assert.True(pooled.AsSpan().SequenceEqual(reference), $"threads {threads} chunk {chunk}: pooled confidence differs from one thread");
        }
    }
}

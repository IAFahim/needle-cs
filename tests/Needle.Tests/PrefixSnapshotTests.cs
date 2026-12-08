using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed unsafe class PrefixSnapshotTests : IDisposable
{
    const int PrefixLength = 100;
    readonly Model model;
    readonly ITestOutputHelper output;
    readonly int[] ids;

    public PrefixSnapshotTests(ITestOutputHelper output)
    {
        Assets.Require();
        this.output = output;
        model = Model.Open(Assets.Model);
        ids = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Assets.Golden, "case0/ids.bin"))).ToArray();
    }

    public void Dispose() => model.Dispose();

    float PooledConfidence(Engine engine)
    {
        var pooled = new float[model.Confidence->Queries * model.Geometry.Dim];
        fixed (float* p = pooled) return engine.ConfidenceLogit(p);
    }

    float[] Observe(Engine engine) => engine.Logits.ToArray().Append(PooledConfidence(engine)).ToArray();

    Engine Primed(out Engine.PrefixSnapshot token)
    {
        var engine = new Engine(model, 512, 16) { Pooling = true };
        engine.Feed(ids.AsSpan(0, PrefixLength), computeLogits: false);
        token = engine.Mark();
        return engine;
    }

    [Fact]
    public void TokenRollbackIsBitIdenticalToReplay()
    {
        using var engine = Primed(out var token);
        Assert.Equal(PrefixLength, token.Length);
        var query = ids.AsSpan(PrefixLength, 24);
        engine.Feed(query);
        var direct = Observe(engine);

        engine.Rewind(token);
        Assert.Equal(PrefixLength, engine.Length);
        engine.Feed(query);
        Assert.Equal(direct, Observe(engine));

        using var replay = new Engine(model, 512, 16) { Pooling = true };
        replay.Feed(ids.AsSpan(0, PrefixLength), computeLogits: false);
        replay.Feed(query);
        Assert.Equal(Observe(replay), Observe(engine));
    }

    [Fact]
    public void TokenRollbackMatchesExportImportRoundTrip()
    {
        using var engine = Primed(out var token);
        var query = ids.AsSpan(PrefixLength, 24);
        var bytes = new byte[(int)engine.PrimedPrefixBytes];
        engine.ExportPrimedPrefix(bytes);

        using var restored = new Engine(model, 512, 16) { Pooling = true };
        var importToken = restored.ImportPrimedPrefix(bytes);
        Assert.Equal(PrefixLength, importToken.Length);
        restored.Feed(query);
        var viaBytes = Observe(restored);

        engine.Rewind(token);
        engine.Feed(query);
        Assert.Equal(viaBytes, Observe(engine));
    }

    [Fact]
    public void SpecTokenRollbackIsBitExact()
    {
        var prefix = new int[] { 500, 600, 700 };
        var tail = new int[] { 800, 900, 1000, 1100 };
        using var viaToken = new Engine(model, 2048, 64, 1) { Pooling = true };
        using var viaBare = new Engine(model, 2048, 64, 1) { Pooling = true };
        viaToken.Feed(prefix, computeLogits: false);
        viaBare.Feed(prefix, computeLogits: false);
        var spec = viaToken.CheckpointSpec();
        viaBare.CheckpointSpec();
        Assert.Equal(prefix.Length, spec.Length);
        viaToken.Feed(tail, computeLogits: true);
        viaBare.Feed(tail, computeLogits: true);
        viaToken.RestoreSpec(spec);
        viaBare.RestoreSpec();
        Assert.Equal(prefix.Length, viaToken.Length);
        viaToken.Feed(tail[..1], computeLogits: true);
        viaBare.Feed(tail[..1], computeLogits: true);
        Assert.True(viaToken.Logits.ToArray().AsSpan().SequenceEqual(viaBare.Logits.ToArray()), "token-path logits diverged");
        Assert.Equal(PooledConfidence(viaBare), PooledConfidence(viaToken));
    }

    [Fact]
    public void StalePrefixTokenThrows()
    {
        using var engine = Primed(out var first);
        engine.Feed(ids.AsSpan(PrefixLength, 8));
        var second = engine.Mark();
        Assert.Throws<ArgumentException>(() => engine.Rewind(first));
        engine.Rewind(second);
        Assert.Equal(PrefixLength + 8, engine.Length);
    }

    [Fact]
    public void NonSpeculativeEngineKeepsPrefixRollback()
    {
        using var engine = new Engine(model, 128, 16, ThreadPolicy.Default.WithThreads(1), null, false);
        engine.Feed([500, 600, 700], computeLogits: false);
        var mark = engine.Mark();
        Assert.Throws<InvalidOperationException>(() => engine.CheckpointSpec());
        Assert.Throws<InvalidOperationException>(() => engine.RestoreSpec());
        Assert.Throws<InvalidOperationException>(() => engine.RestoreSpec(mark));
        Assert.Throws<InvalidOperationException>(() => engine.RestoreSpec(default));
        engine.Feed([800], computeLogits: false);
        engine.Rewind(mark);
        Assert.Equal(3, engine.Length);
    }

    [Fact]
    public void DefaultSessionsDoNotAllocatePromptLookupHistory()
    {
        var tools = File.ReadAllText(Assets.Tools);
        var ordinary = new NeedleOptions();
        var lookup = new NeedleOptions { PromptLookup = true };
        Assert.False(ordinary.PromptLookup);

        long Measure(NeedleOptions options)
        {
            var before = GC.GetAllocatedBytesForCurrentThread();
            using var session = new NeedleSession(model, tools, options);
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Measure(ordinary);
        Measure(lookup);
        var ordinaryBytes = long.MaxValue;
        var lookupBytes = long.MaxValue;
        for (var sample = 0; sample < 6; sample++)
        {
            if ((sample & 1) == 0)
            {
                ordinaryBytes = Math.Min(ordinaryBytes, Measure(ordinary));
                lookupBytes = Math.Min(lookupBytes, Measure(lookup));
            }
            else
            {
                lookupBytes = Math.Min(lookupBytes, Measure(lookup));
                ordinaryBytes = Math.Min(ordinaryBytes, Measure(ordinary));
            }
        }

        var expectedHistoryBytes = Math.Min(ordinary.Context, model.Geometry.MaxSeq) * sizeof(int);
        Assert.InRange(lookupBytes - ordinaryBytes, expectedHistoryBytes, expectedHistoryBytes + 128);
    }

    [Fact]
    public void ForeignAndStaleSpecTokensThrow()
    {
        using var engine = Primed(out var prefix);
        var draft = engine.CheckpointSpec();
        Assert.Throws<ArgumentException>(() => engine.Rewind(draft));
        Assert.Throws<ArgumentException>(() => engine.RestoreSpec(prefix));
        engine.Feed(ids.AsSpan(PrefixLength, 4));
        var newer = engine.CheckpointSpec();
        Assert.Throws<ArgumentException>(() => engine.RestoreSpec(draft));
        engine.RestoreSpec(newer);
        Assert.Equal(PrefixLength + 4, engine.Length);
        engine.Rewind(prefix);
        Assert.Equal(PrefixLength, engine.Length);
    }

    [Fact]
    public void ResetInvalidatesSnapshotsEvenAfterFeedingTheSameTail()
    {
        using var engine = new Engine(model, 128, 16);
        engine.Feed([500, 600, 700], computeLogits: false);
        var mark = engine.Mark();
        var draft = engine.CheckpointSpec();
        engine.Reset();
        engine.Feed([800, 600, 700]);
        Assert.Throws<ArgumentException>(() => engine.Rewind(mark));
        Assert.Throws<ArgumentException>(() => engine.RestoreSpec(draft));
        engine.Rewind();
        Assert.Equal(0, engine.Length);
    }

    [Fact]
    public void EnginesWithIdenticalMarksRejectEachOthersSnapshots()
    {
        using var first = Primed(out var firstMark);
        using var second = Primed(out var secondMark);
        var draft = first.CheckpointSpec();
        second.CheckpointSpec();
        Assert.Throws<ArgumentException>(() => second.Rewind(firstMark));
        Assert.Throws<ArgumentException>(() => second.RestoreSpec(draft));
        second.Rewind(secondMark);
    }

    [Fact]
    public void TokenRollbackAllocatesNothing()
    {
        using var engine = Primed(out var token);
        engine.Feed(ids.AsSpan(PrefixLength, 8));
        engine.Rewind(token);
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var i = 0; i < 1000; i++) engine.Rewind(token);
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());
    }
}

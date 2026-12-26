#if NET10_0_OR_GREATER && !ENABLE_IL2CPP
#define NEEDLE_SIMD
#endif
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
#if NEEDLE_SIMD
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

using NoAutoStaticsCleanup = Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanupAttribute;

namespace Needle
{

internal unsafe struct CrossMemory
{
    public sbyte* Keys;
    public float* KeyScales;
    public sbyte* Values;
    public float* ValueScales;
    public int Frames;
}

public delegate void LayerObserver(int layer, ReadOnlySpan<float> stream);

public unsafe class EngineCore<TClock> : IDisposable where TClock : struct, IStageClock
{
    const int Lanes = 4;
    const int ConvTaps = 3;
    const int EngramHistory = 9;
    const int EngramTaps = 4;

    readonly Model model;
    readonly TClock clock;
    readonly Pool pool;
    readonly bool ownsPool;
    internal float* Alignment;
    internal int AlignmentFromLayer;
    float* captureBuffer;
    long captureCapacity;

    void EnsureCaptureBuffer(int frames)
    {
        var needed = (long)chunk * g.Heads * frames;
        if (needed <= captureCapacity) return;
        if (captureBuffer != null) Mem.Free(captureBuffer);
        captureBuffer = (float*)Mem.AllocZeroed((nuint)needed * 4);
        captureCapacity = needed;
    }
    readonly Geometry g;
    readonly int chunk;
    readonly int capacity;
    readonly int dim;
    readonly int streamWidth;
    readonly int qWidth, kWidth, vWidth, historyPerLayer;
    readonly float embeddingScale;
    Arena arena;

    float* stream, nextStream, normalizedStream, preOut, postOut, resOut, postGate, residualMix;
    Activations streamAct, dimAct, headAct;
    float* input, residual, quantizedInput, qRaw, kRaw, vRaw, qConv, kConv, vConv, gateOut, attnOut, attnProj, scratch;
    float* engramInput, engramKey, engramConv, engramValueBuffer, logits;
    float* ropeCos, ropeSin, ropeFreq, keyScale, valueScale;
    sbyte* queryInt8, keyCache, valueCache;
    float* queryScale;
    int* engramRows;
    TeamBarrier* barrier;
    float* attnPartials;
    int* attnArrivals;
    int* stealCursors;
    float* gatePeaks;
    float* mlpScratch;
    float* mlpPrivate;
    float* mlpBack;
    float* streamPrivate;
    int mlpPrivateStride;
    LayerWeights* blockTable;
    EngramSite* siteTable;

    readonly float* state;
    readonly float* snapshot;
    readonly nuint stateBytes, historyBytes, poolBytes;
    readonly int poolRows;
    int* snapshotTokens;
    float* snapshotPoolMax, snapshotPoolSum, snapshotPoolAcc;
    bool historyPending, poolPending;
    float* specSnapshot;
    int specLength;
    float* qkvHistory, engramHistory;
    int* previousTokens;
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static long nextSnapshotOwner;
    readonly long snapshotOwner = Interlocked.Increment(ref nextSnapshotOwner);
    bool hasPrefix;
    int markedLength;
    int prefixVersion;
    int specVersion;
    int lastForwardCount;

    public int ChunkSize => chunk;
    float* poolMax, poolSum, poolAcc, poolCells, cell;
    bool pooling;
    CrossMemory cross;
    readonly int slotCount;
    readonly SlotView[]? slotViews;
    float* batchLogits;
    float* batchQ, batchK, batchV;
    float* batchEngramStage;

    public int Length { get; private set; }

    internal long StateBytes => (long)stateBytes;

    public LayerObserver? Observer { get; set; }

    public int Greedy() => Ops.ArgMax(logits, model.Embedding.Rows);

    public ReadOnlySpan<float> Logits => new(logits, model.Embedding.Rows);

    static nuint Align64(nuint bytes) => (bytes + 63) & ~(nuint)63;

    static nuint SlotBytes<T>(nuint count) where T : unmanaged => Align64(count * (nuint)sizeof(T));

    internal EngineCore(Model model, int contextLength, int chunkSize, ThreadPolicy policy, Pool? shared, TClock clock, int slots = 0, bool speculative = true)
    {
        Kernels.EnsureDefault();
        this.model = model;
        this.clock = clock;
        ownsPool = shared == null;
        pool = shared ?? new Pool(policy);
        g = model.Geometry;
        chunk = chunkSize;
        capacity = Math.Min(contextLength, g.MaxSeq);
        dim = g.Dim;
        streamWidth = Lanes * dim;
        qWidth = g.QueryWidth;
        kWidth = g.KeyWidth;
        vWidth = g.ValueWidth;
        historyPerLayer = (ConvTaps - 1) * (qWidth + kWidth + vWidth);
        embeddingScale = MathF.Sqrt(dim);

        var members = Math.Max(pool.Members, 1);
        var streamStride = (streamWidth / Cq.GroupSize + 7) & ~7;
        var dimStride = (dim / Cq.GroupSize + 7) & ~7;
        poolRows = model.Confidence != null ? (g.Layers + 1) * model.Confidence->Probes : 0;
        var poolFloats = poolRows * (dim + 2);
        var stateFloats = (nuint)(g.Layers * historyPerLayer + g.SiteCount * EngramHistory * dim + 2 + poolFloats);
        var mlpBaseScratch = HadamardMlp.ScratchFloats(dim, g.HadaRows * g.HadaCols);
        mlpPrivateStride = ((dim + 15) & ~15) + ((mlpBaseScratch + 15) & ~15);
        var half = g.QkDim / 2;
        var totalArena =
            3 * SlotBytes<float>((nuint)(chunk * streamWidth))
            + 2 * SlotBytes<float>((nuint)(chunk * Lanes))
            + 2 * SlotBytes<float>((nuint)(chunk * Lanes * Lanes))
            + SlotBytes<float>((nuint)(chunk * Lanes))
            + 3 * SlotBytes<float>((nuint)(chunk * dim))
            + SlotBytes<sbyte>((nuint)(chunk * streamWidth)) + 2 * SlotBytes<float>((nuint)(chunk * streamStride))
            + SlotBytes<sbyte>((nuint)(chunk * dim)) + 2 * SlotBytes<float>((nuint)(chunk * dimStride))
            + SlotBytes<sbyte>((nuint)dim) + 2 * SlotBytes<float>((nuint)dimStride)
            + SlotBytes<float>((nuint)((chunk + ConvTaps - 1) * qWidth))
            + SlotBytes<float>((nuint)((chunk + ConvTaps - 1) * kWidth))
            + SlotBytes<float>((nuint)((chunk + ConvTaps - 1) * vWidth))
            + SlotBytes<float>((nuint)(chunk * qWidth))
            + SlotBytes<float>((nuint)(chunk * kWidth))
            + SlotBytes<float>((nuint)(chunk * vWidth))
            + 2 * SlotBytes<float>((nuint)(chunk * g.OutputWidth))
            + SlotBytes<float>((nuint)(chunk * dim))
            + SlotBytes<float>((nuint)(4 * dim))
            + 3 * SlotBytes<float>((nuint)(chunk * dim))
            + SlotBytes<float>((nuint)((chunk + EngramHistory) * dim))
            + SlotBytes<float>((nuint)model.Embedding.Rows)
            + SlotBytes<sbyte>((nuint)(chunk * qWidth))
            + SlotBytes<float>((nuint)(chunk * g.Heads))
            + SlotBytes<int>((nuint)(chunk * g.EngramTables))
            + SlotBytes<TeamBarrier>(1)
            + (Attention.CanSplitPositions ? SlotBytes<float>((nuint)chunk * (nuint)g.KvHeads * 8 * Attention.PartialFloats) : 0)
            + SlotBytes<int>((nuint)chunk * (nuint)g.KvHeads)
            + SlotBytes<int>(8 * 16)
            + SlotBytes<float>((nuint)(Math.Max(g.Heads, 8) * 16))
            + SlotBytes<float>((nuint)(mlpBaseScratch + members * Math.Max(128, 4 * g.HadaCols) + 16))
            + SlotBytes<float>((nuint)(members * mlpPrivateStride))
            + SlotBytes<float>((nuint)HadamardMlp.TeamBackFloats(g.HadaRows * g.HadaCols))
            + SlotBytes<float>((nuint)(members * streamWidth))
            + SlotBytes<LayerWeights>((nuint)g.Layers)
            + (g.SiteCount > 0 ? SlotBytes<EngramSite>((nuint)g.SiteCount) : 0)
            + SlotBytes<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)kWidth)
            + SlotBytes<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)vWidth)
            + 2 * SlotBytes<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads)
            + SlotBytes<float>((nuint)half)
            + 2 * SlotBytes<float>((nuint)(capacity * half))
            + SlotBytes<float>((nuint)dim)
            + (poolRows > 0 ? SlotBytes<float>((nuint)(chunk * dim)) : 0)
            + 2 * SlotBytes<float>(stateFloats);
        slotCount = Math.Max(0, slots);
        if (slotCount > 0)
        {
            var perSlot =
                2 * SlotBytes<float>(stateFloats)
                + SlotBytes<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)kWidth)
                + SlotBytes<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)vWidth)
                + 2 * SlotBytes<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads)
                + SlotBytes<float>((nuint)dim);
            totalArena +=
                (nuint)slotCount * perSlot
                + SlotBytes<float>((nuint)chunk * (nuint)model.Embedding.Rows)
                + SlotBytes<float>((nuint)(chunk * ConvTaps) * (nuint)qWidth)
                + SlotBytes<float>((nuint)(chunk * ConvTaps) * (nuint)kWidth)
                + SlotBytes<float>((nuint)(chunk * ConvTaps) * (nuint)vWidth)
                + SlotBytes<float>((nuint)chunk * (nuint)(EngramHistory + 1) * (nuint)dim);
        }
        arena = new Arena(totalArena + 4096);

        stream = arena.TakeUncleared<float>((nuint)(chunk * streamWidth));
        nextStream = arena.TakeUncleared<float>((nuint)(chunk * streamWidth));
        normalizedStream = arena.TakeUncleared<float>((nuint)(chunk * streamWidth));
        preOut = arena.Take<float>((nuint)(chunk * Lanes));
        postOut = arena.Take<float>((nuint)(chunk * Lanes));
        resOut = arena.Take<float>((nuint)(chunk * Lanes * Lanes));
        postGate = arena.Take<float>((nuint)(chunk * Lanes));
        residualMix = arena.Take<float>((nuint)(chunk * Lanes * Lanes));
        input = arena.TakeUncleared<float>((nuint)(chunk * dim));
        residual = arena.TakeUncleared<float>((nuint)(chunk * dim));
        quantizedInput = arena.TakeUncleared<float>((nuint)(chunk * dim));
        var fourBitModel = model.ProjectionBits == 4;
        streamAct = new Activations(ref arena, chunk, streamWidth, fourBitModel);
        dimAct = new Activations(ref arena, chunk, dim, fourBitModel);
        headAct = new Activations(ref arena, 1, dim, fourBitModel);
        qRaw = arena.Take<float>((nuint)((chunk + ConvTaps - 1) * qWidth));
        kRaw = arena.Take<float>((nuint)((chunk + ConvTaps - 1) * kWidth));
        vRaw = arena.Take<float>((nuint)((chunk + ConvTaps - 1) * vWidth));
        qConv = arena.TakeUncleared<float>((nuint)(chunk * qWidth));
        kConv = arena.TakeUncleared<float>((nuint)(chunk * kWidth));
        vConv = arena.TakeUncleared<float>((nuint)(chunk * vWidth));
        gateOut = arena.TakeUncleared<float>((nuint)(chunk * g.OutputWidth));
        attnOut = arena.TakeUncleared<float>((nuint)(chunk * g.OutputWidth));
        attnProj = arena.TakeUncleared<float>((nuint)(chunk * dim));
        scratch = arena.Take<float>((nuint)(4 * dim));
        engramInput = arena.TakeUncleared<float>((nuint)(chunk * dim));
        engramKey = arena.TakeUncleared<float>((nuint)(chunk * dim));
        engramConv = arena.TakeUncleared<float>((nuint)(chunk * dim));
        engramValueBuffer = arena.Take<float>((nuint)((chunk + EngramHistory) * dim));
        logits = arena.Take<float>((nuint)model.Embedding.Rows);
        queryInt8 = arena.TakeUncleared<sbyte>((nuint)(chunk * qWidth));
        queryScale = arena.Take<float>((nuint)(chunk * g.Heads));
        engramRows = arena.Take<int>((nuint)(chunk * g.EngramTables));
        barrier = arena.Take<TeamBarrier>(1);
        attnPartials = Attention.CanSplitPositions ? arena.Take<float>((nuint)chunk * (nuint)g.KvHeads * 8 * Attention.PartialFloats) : null;
        attnArrivals = arena.Take<int>((nuint)chunk * (nuint)g.KvHeads);
        stealCursors = arena.Take<int>(8 * 16);
        gatePeaks = arena.Take<float>((nuint)(Math.Max(g.Heads, 8) * 16));
        mlpScratch = arena.Take<float>((nuint)(mlpBaseScratch + members * Math.Max(128, 4 * g.HadaCols) + 16));
        mlpPrivate = arena.Take<float>((nuint)(members * mlpPrivateStride));
        mlpBack = arena.Take<float>((nuint)HadamardMlp.TeamBackFloats(g.HadaRows * g.HadaCols));
        streamPrivate = arena.Take<float>((nuint)(members * streamWidth));
        blockTable = arena.TakeUncleared<LayerWeights>((nuint)g.Layers);
        for (var l = 0; l < g.Layers; l++) blockTable[l] = model.Blocks[l];
        if (g.SiteCount > 0)
        {
            siteTable = arena.TakeUncleared<EngramSite>((nuint)g.SiteCount);
            for (var s = 0; s < g.SiteCount; s++) siteTable[s] = model.Sites[s];
        }
        keyCache = arena.TakeUncleared<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)kWidth);
        valueCache = arena.TakeUncleared<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)vWidth);
        keyScale = arena.TakeUncleared<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads);
        valueScale = arena.TakeUncleared<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads);
        BuildRopeTables();

        cell = arena.Take<float>((nuint)dim);
        poolCells = poolRows > 0 ? arena.Take<float>((nuint)(chunk * dim)) : null;
        stateBytes = stateFloats * sizeof(float);
        state = arena.Take<float>(stateFloats);
        snapshot = arena.Take<float>(stateFloats);
        specSnapshot = speculative ? (float*)Mem.Alloc(stateBytes) : null;
        qkvHistory = state;
        engramHistory = state + g.Layers * historyPerLayer;
        previousTokens = (int*)(engramHistory + g.SiteCount * EngramHistory * dim);
        poolMax = (float*)(previousTokens + 2);
        poolSum = poolMax + poolRows;
        poolAcc = poolSum + poolRows;
        historyBytes = (nuint)((byte*)previousTokens - (byte*)state);
        poolBytes = (nuint)poolFloats * sizeof(float);
        snapshotTokens = (int*)(snapshot + ((float*)previousTokens - state));
        snapshotPoolMax = snapshot + (poolMax - state);
        snapshotPoolSum = snapshot + (poolSum - state);
        snapshotPoolAcc = snapshot + (poolAcc - state);
        ResetPool();
        if (slotCount > 0)
        {
            slotViews = new SlotView[slotCount];
            for (var s = 0; s < slotCount; s++)
            {
                ref var view = ref slotViews[s];
                view.State = arena.Take<float>(stateFloats);
                view.Snapshot = arena.Take<float>(stateFloats);
                view.Keys = arena.TakeUncleared<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)kWidth);
                view.Values = arena.TakeUncleared<sbyte>((nuint)capacity * (nuint)g.Layers * (nuint)vWidth);
                view.KeyScales = arena.TakeUncleared<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads);
                view.ValueScales = arena.TakeUncleared<float>((nuint)capacity * (nuint)g.Layers * (nuint)g.KvHeads);
                view.Cell = arena.Take<float>((nuint)dim);
                ResetView(ref view);
            }
            batchLogits = arena.Take<float>((nuint)chunk * (nuint)model.Embedding.Rows);
            batchQ = arena.Take<float>((nuint)(chunk * ConvTaps) * (nuint)qWidth);
            batchK = arena.Take<float>((nuint)(chunk * ConvTaps) * (nuint)kWidth);
            batchV = arena.Take<float>((nuint)(chunk * ConvTaps) * (nuint)vWidth);
            batchEngramStage = arena.Take<float>((nuint)chunk * (nuint)(EngramHistory + 1) * (nuint)dim);
        }
    }

    void ResetPool()
    {
        if (model.Confidence == null) return;
        for (var i = 0; i < poolRows; i++) poolMax[i] = -1e30f;
    }

    float* HistoryRead(float* live) => historyPending ? snapshot + (live - state) : live;

    void RestorePoolRow(int index)
    {
        poolMax[index] = snapshotPoolMax[index];
        poolSum[index] = snapshotPoolSum[index];
        Buffer.MemoryCopy(snapshotPoolAcc + (long)index * dim, poolAcc + (long)index * dim, dim * 4, dim * 4);
    }

    void RestorePool()
    {
        if (!poolPending) return;
        Buffer.MemoryCopy(snapshotPoolMax, poolMax, poolBytes, poolBytes);
        poolPending = false;
    }

    internal bool Pooling
    {
        get => pooling;
        set => pooling = value && model.Confidence != null;
    }

    internal void Attach(in CrossMemory memory) => cross = memory;

    void PoolTokens(int row, int count, bool initial)
    {
        var probes = model.Confidence->Probes;
        if (poolPending)
            for (var p = 0; p < probes; p++) RestorePoolRow(row * probes + p);
        for (var t = 0; t < count; t++)
            PoolStream(model.Confidence, stream + (long)t * streamWidth, row, initial, poolMax, poolSum, poolAcc);
    }

    [SkipLocalsInit]
    static void PoolStream(ProbeHead* head, float* s, int row, bool initial, float* poolMax, float* poolSum, float* poolAcc)
    {
        var dim = head->Dim;
        var cell = stackalloc float[dim];
        if (initial) Buffer.MemoryCopy(s, cell, dim * 4, dim * 4);
        else Ops.Mix4(s, dim, 0.25f, 0.25f, 0.25f, 0.25f, cell);
        PoolCells(head, cell, dim, row, 1, 0, 1, poolMax, poolSum, poolAcc);
    }

    static void MixCells(float* stream, float* cells, int count, int dim, int member, int members)
    {
        Shard(count, member, members, out var first, out var share);
        for (var t = first; t < first + share; t++)
            Ops.Mix4(stream + (long)t * Lanes * dim, dim, 0.25f, 0.25f, 0.25f, 0.25f, cells + (long)t * dim);
    }

    static void PoolCells(ProbeHead* head, float* cells, int cellStride, int row, int count, int firstProbe, int probeStep, float* poolMax, float* poolSum, float* poolAcc)
    {
        var probes = head->Probes;
        var dim = head->Dim;
        var inverseRoot = 1f / MathF.Sqrt(dim);
        for (var t = 0; t < count; t++)
        {
            var cell = cells + (long)t * cellStride;
            for (var p = firstProbe; p < probes; p += probeStep)
            {
                var index = row * probes + p;
                var score = Ops.Dot(cell, head->ProbeVectors + (long)index * dim, dim) * inverseRoot;
                var acc = poolAcc + (long)index * dim;
                if (score > poolMax[index])
                {
                    var rescale = MathF.Exp(poolMax[index] - score);
                    poolSum[index] = poolSum[index] * rescale + 1f;
                    Ops.ScaleAdd(acc, rescale, cell, 1f, dim);
                    poolMax[index] = score;
                }
                else
                {
                    var weight = MathF.Exp(score - poolMax[index]);
                    poolSum[index] += weight;
                    Ops.AddScaled(acc, cell, weight, dim);
                }
            }
        }
    }

    internal float ConfidenceLogit(float* pooledOut)
    {
        var scratch = (float*)Mem.AllocZeroed((nuint)((g.Layers + 1) * model.Confidence->Probes * (dim + 1)) * 4);
        var logit = ConfidenceLogit(pooledOut, scratch);
        Mem.Free(scratch);
        return logit;
    }

    internal float ConfidenceLogit(float* pooledOut, float* scratchRows)
    {
        RestorePool();
        var head = model.Confidence;
        var probes = head->Probes;
        var rows = (g.Layers + 1) * probes;
        var vectors = scratchRows;
        var weights = scratchRows + (long)rows * dim;
        var inverseRoot = 1f / MathF.Sqrt(dim);
        for (var i = 0; i < rows; i++)
        {
            var v = vectors + (long)i * dim;
            Ops.ScaleAdd(v, 0f, poolAcc + (long)i * dim, 1f / poolSum[i], dim);
            Ops.RmsUnit(v, dim, v);
            Ops.ScaleAdd(v, head->Gain[i], v, 0f, dim);
        }
        var logit = head->Bias[0];
        for (var q = 0; q < head->Queries; q++)
        {
            for (var i = 0; i < rows; i++)
                weights[i] = Ops.Dot(vectors + (long)i * dim, head->QueryVectors + (long)q * dim, dim) * inverseRoot + head->RowBias[q * rows + i];
            Ops.Softmax(weights, rows);
            var pooled = pooledOut + q * dim;
            Mem.Clear(pooled, (nuint)dim * 4);
            for (var i = 0; i < rows; i++) Ops.AddScaled(pooled, vectors + (long)i * dim, weights[i], dim);
        }
        logit += Ops.Dot(pooledOut, head->Projection, head->Queries * dim);
        return logit;
    }

    internal static void RopeFrequencies(float theta, int qkDim, float* freq, int half)
    {
        for (var i = 0; i < half; i++)
            freq[i] = 1f / MathF.Pow(theta, 2f * i / qkDim);
    }

    void BuildRopeTables()
    {
        var half = g.QkDim / 2;
        ropeFreq = arena.Take<float>((nuint)half);
        RopeFrequencies(g.RopeTheta, g.QkDim, ropeFreq, half);
        ropeCos = arena.TakeUncleared<float>((nuint)(capacity * half));
        ropeSin = arena.TakeUncleared<float>((nuint)(capacity * half));
        for (var p = 0; p < capacity; p++)
            for (var i = 0; i < half; i++)
            {
                var angle = p * ropeFreq[i];
#if NETSTANDARD2_1
                ropeCos[p * half + i] = MathF.Cos(angle);
                ropeSin[p * half + i] = MathF.Sin(angle);
#else
                (ropeSin[p * half + i], ropeCos[p * half + i]) = MathF.SinCos(angle);
#endif
            }
    }

    public void Reset()
    {
        Mem.Clear(state, stateBytes);
        ResetPool();
        historyPending = false;
        poolPending = false;
        Length = 0;
        markedLength = 0;
        hasPrefix = false;
        prefixVersion++;
        specVersion++;
    }

    internal void CopyFrom(EngineCore<TClock> source, bool copyLogits = true)
    {
        Buffer.MemoryCopy(source.state, state, stateBytes, stateBytes);
        Length = source.Length;
        if (copyLogits) CopyPrefix(source.logits, logits, 0, model.Embedding.Rows);
        for (var l = 0; l < g.Layers; l++)
        {
            CopyPrefix(source.keyCache, keyCache, (long)l * capacity * kWidth, (long)Length * kWidth);
            CopyPrefix(source.valueCache, valueCache, (long)l * capacity * vWidth, (long)Length * vWidth);
            CopyPrefix(source.keyScale, keyScale, (long)l * capacity * g.KvHeads, (long)Length * g.KvHeads);
            CopyPrefix(source.valueScale, valueScale, (long)l * capacity * g.KvHeads, (long)Length * g.KvHeads);
        }
    }

    public readonly struct PrefixSnapshot
    {
        public readonly int Length;
        internal readonly int Token0;
        internal readonly int Token1;
        internal readonly int Version;
        internal readonly long Owner;

        internal PrefixSnapshot(int length, int token0, int token1, int version, long owner)
        {
            Length = length;
            Token0 = token0;
            Token1 = token1;
            Version = version;
            Owner = owner;
        }
    }

    internal int MarkedLength => markedLength;

    internal long PrimedPrefixBytes =>
        sizeof(int) + (long)stateBytes +
        (long)g.Layers * markedLength * (kWidth + vWidth + 2L * g.KvHeads * sizeof(float));

    internal void ExportPrimedPrefix(Span<byte> destination)
    {
        if (destination.Length < PrimedPrefixBytes) throw new ArgumentException("primed prefix buffer too small");
        fixed (byte* dst = destination)
        {
            *(int*)dst = markedLength;
            var at = dst + sizeof(int);
            Buffer.MemoryCopy(snapshot, at, stateBytes, stateBytes);
            at += stateBytes;
            for (var l = 0; l < g.Layers; l++)
            {
                var keys = (long)markedLength * kWidth;
                var values = (long)markedLength * vWidth;
                var scales = (long)markedLength * g.KvHeads * sizeof(float);
                Buffer.MemoryCopy(keyCache + (long)l * capacity * kWidth, at, keys, keys);
                at += keys;
                Buffer.MemoryCopy(valueCache + (long)l * capacity * vWidth, at, values, values);
                at += values;
                Buffer.MemoryCopy(keyScale + (long)l * capacity * g.KvHeads, at, scales, scales);
                at += scales;
                Buffer.MemoryCopy(valueScale + (long)l * capacity * g.KvHeads, at, scales, scales);
                at += scales;
            }
        }
    }

    internal PrefixSnapshot ImportPrimedPrefix(ReadOnlySpan<byte> source)
    {
        if (source.Length < sizeof(int)) throw new ArgumentException("primed prefix is truncated");
        int length;
        fixed (byte* src = source)
        {
            length = *(int*)src;
            if (length < 0 || length > capacity) throw new ArgumentException("primed prefix length exceeds context capacity");
            var expected = sizeof(int) + (long)stateBytes +
                (long)g.Layers * length * (kWidth + vWidth + 2L * g.KvHeads * sizeof(float));
            if (source.Length < expected) throw new ArgumentException("primed prefix is truncated");
            var at = src + sizeof(int);
            Buffer.MemoryCopy(at, state, stateBytes, stateBytes);
            Buffer.MemoryCopy(at, snapshot, stateBytes, stateBytes);
            at += stateBytes;
            for (var l = 0; l < g.Layers; l++)
            {
                var keys = (long)length * kWidth;
                var values = (long)length * vWidth;
                var scales = (long)length * g.KvHeads * sizeof(float);
                Buffer.MemoryCopy(at, keyCache + (long)l * capacity * kWidth, keys, keys);
                at += keys;
                Buffer.MemoryCopy(at, valueCache + (long)l * capacity * vWidth, values, values);
                at += values;
                Buffer.MemoryCopy(at, keyScale + (long)l * capacity * g.KvHeads, scales, scales);
                at += scales;
                Buffer.MemoryCopy(at, valueScale + (long)l * capacity * g.KvHeads, scales, scales);
                at += scales;
            }
            Length = length;
            markedLength = length;
            hasPrefix = true;
            historyPending = false;
            poolPending = false;
            prefixVersion++;
        }
        return new PrefixSnapshot(length, previousTokens[0], previousTokens[1], prefixVersion, snapshotOwner);
    }

    static void CopyPrefix<T>(T* from, T* to, long offset, long count) where T : unmanaged =>
        Buffer.MemoryCopy(from + offset, to + offset, count * sizeof(T), count * sizeof(T));

    public PrefixSnapshot Mark()
    {
        if (!historyPending) Buffer.MemoryCopy(state, snapshot, historyBytes, historyBytes);
        snapshotTokens[0] = previousTokens[0];
        snapshotTokens[1] = previousTokens[1];
        if (!poolPending) Buffer.MemoryCopy(poolMax, snapshotPoolMax, poolBytes, poolBytes);
        markedLength = Length;
        hasPrefix = true;
        prefixVersion++;
        return new PrefixSnapshot(markedLength, previousTokens[0], previousTokens[1], prefixVersion, snapshotOwner);
    }

    public void Rewind()
    {
        if (!hasPrefix)
        {
            Reset();
            return;
        }
        previousTokens[0] = snapshotTokens[0];
        previousTokens[1] = snapshotTokens[1];
        historyPending = true;
        poolPending = poolRows > 0;
        Length = markedLength;
    }

    public void Rewind(in PrefixSnapshot token)
    {
        if (token.Owner != snapshotOwner || token.Version <= 0 || token.Version != prefixVersion || token.Length != markedLength ||
            token.Token0 != snapshotTokens[0] || token.Token1 != snapshotTokens[1])
            throw new ArgumentException("stale or foreign prefix snapshot");
        Rewind();
    }

    internal PrefixSnapshot CheckpointSpec()
    {
        if (specSnapshot == null) throw new InvalidOperationException("speculative snapshots are disabled");
        Buffer.MemoryCopy(state, specSnapshot, stateBytes, stateBytes);
        specLength = Length;
        specVersion++;
        return new PrefixSnapshot(specLength, previousTokens[0], previousTokens[1], -specVersion, snapshotOwner);
    }

    internal void RestoreSpec()
    {
        if (specSnapshot == null) throw new InvalidOperationException("speculative snapshots are disabled");
        Buffer.MemoryCopy(specSnapshot, state, stateBytes, stateBytes);
        Length = specLength;
    }

    internal void RestoreSpec(in PrefixSnapshot token)
    {
        if (specSnapshot == null) throw new InvalidOperationException("speculative snapshots are disabled");
        if (token.Owner != snapshotOwner || token.Version >= 0 || token.Version != -specVersion || token.Length != specLength)
            throw new ArgumentException("stale or foreign speculative snapshot");
        var snapTokens = (int*)((byte*)specSnapshot + ((byte*)previousTokens - (byte*)state));
        if (token.Token0 != snapTokens[0] || token.Token1 != snapTokens[1])
            throw new ArgumentException("stale or foreign speculative snapshot");
        RestoreSpec();
    }

    public void Feed(ReadOnlySpan<int> tokens, bool computeLogits = true)
    {
        if (Length + tokens.Length > capacity) throw new InvalidOperationException("context capacity exceeded");
        fixed (int* all = tokens)
            for (var start = 0; start < tokens.Length; start += chunk)
            {
                var count = Math.Min(chunk, tokens.Length - start);
                var last = start + count == tokens.Length;
                Forward(all + start, count, Length, last && computeLogits);
                RememberTokens(all + start, count);
                Length += count;
            }
    }

    void RememberTokens(int* tokens, int count)
    {
        if (count >= 2) { previousTokens[0] = tokens[count - 2]; previousTokens[1] = tokens[count - 1]; }
        else { previousTokens[0] = previousTokens[1]; previousTokens[1] = tokens[0]; }
    }

    void Forward(int* tokens, int count, int position, bool wantLogits)
    {
        lastForwardCount = count;
        clock.Begin();
        for (var t = 0; t < count; t++)
        {
            Quant.GatherRow(model.Embedding, tokens[t], scratch);
            var row = stream + (long)t * streamWidth;
            Ops.AddScaled(scratch, scratch, embeddingScale - 1f, dim);
            for (var lane = 0; lane < Lanes; lane++) Buffer.MemoryCopy(scratch, row + lane * dim, dim * 4, dim * 4);
        }
        EngramHash.Rows(g, tokens, count, position, previousTokens, engramRows);
        clock.Lap(Stage.Embed);
        if (count == 1 && Observer == null)
        {
            if (Alignment != null && cross.Frames > 0) EnsureCaptureBuffer(cross.Frames);
            if (pooling) RestorePool();
            RunTokenTeam(position, wantLogits);
            historyPending = false;
            return;
        }
        if (count > 1 && cross.Frames == 0 && Observer == null)
        {
            if (pooling) RestorePool();
            RunBatchTeam(position, count, wantLogits);
            historyPending = false;
            return;
        }
        Observer?.Invoke(-1, new ReadOnlySpan<float>(stream, count * streamWidth));
        if (pooling) PoolTokens(0, count, true);
        for (var layer = 0; layer < g.Layers; layer++)
        {
            RunLayer(layer, count, position);
            if (pooling) PoolTokens(layer + 1, count, false);
            Observer?.Invoke(layer, new ReadOnlySpan<float>(stream, count * streamWidth));
        }
        historyPending = false;
        if (pooling) poolPending = false;
        if (wantLogits) ComputeLogits(count - 1);
    }

    void RunLayer(int l, int count, int position)
    {
        if (cross.Frames != 0) { RunLayerLegacy(l, count, position); return; }
        RunLayerTeam(l, count, position);
    }

    [StructLayout(LayoutKind.Sequential)]
    unsafe struct LayerJob
    {
        public TeamBarrier* Barrier;
        public int ProjectionBits;
        public TClock Clock;
        public int Members, Layer, Lane, Count, Position, Capacity, HasEngram;
        public Geometry Geometry;
        public LayerWeights Weights;
        public HyperConnections Hyper;
        public EngramSite Engram;
        public Activations StreamAct, DimAct;
        public float* Stream;
        public float* Next;
        public float* Normed;
        public float* Input;
        public float* Residual;
        public float* Quantized;
        public float* QRaw;
        public float* KRaw;
        public float* VRaw;
        public float* QConv;
        public float* KConv;
        public float* VConv;
        public float* GateOut;
        public float* AttnOut;
        public float* AttnProj;
        public float* EngramInput;
        public float* EngramKey;
        public float* EngramConv;
        public float* EngramValueBuffer;
        public float* QueryScale;
        public float* KeyScale;
        public float* ValueScale;
        public float* RopeCos;
        public float* RopeSin;
        public float* ResidualMix;
        public float* PostGate;
        public float* PreOut;
        public float* PostOut;
        public float* ResOut;
        public float* AttnPartials;
        public float* QkvBase;
        public float* EngramBase;
        public float* QkvLive;
        public float* EngramLive;
        public sbyte* QueryInt8;
        public sbyte* KeyCache;
        public sbyte* ValueCache;
        public int* EngramRows;
        public int* AttnArrivals;
        public MlpWeights* Mlp;
        public float* MlpScratch;
    }

    static void Shard(int tasks, int member, int members, out int first, out int count)
    {
        var q = tasks / members;
        var r = tasks % members;
        first = member * q + Math.Min(member, r);
        count = q + (member < r ? 1 : 0);
    }

    internal struct DecodeJob
    {
        public TeamBarrier* Barrier;
        public TClock Clock;
        public int Members, Count, Position, Capacity, HistoryPerLayer, WantLogits;
        public Geometry Geometry;
        public LayerWeights* Blocks;
        public EngramSite* Sites;
        public HyperConnections Hyper;
        public Cq Embedding;
        public float* FinalNorm;
        public Activations StreamAct, DimAct, HeadAct;
        public float* Stream;
        public float* Next;
        public float* Normed;
        public float* Input;
        public float* Residual;
        public float* Quantized;
        public float* QRaw;
        public float* KRaw;
        public float* VRaw;
        public float* QConv;
        public float* KConv;
        public float* VConv;
        public float* GateOut;
        public float* AttnOut;
        public float* AttnProj;
        public float* EngramInput;
        public float* EngramKey;
        public float* EngramConv;
        public float* EngramValueBuffer;
        public float* QueryScale;
        public float* KeyScale;
        public float* ValueScale;
        public float* RopeCos;
        public float* RopeSin;
        public float* ResidualMix;
        public float* PostGate;
        public float* PreOut;
        public float* PostOut;
        public float* ResOut;
        public float* AttnPartials;
        public float* QkvBase;
        public float* EngramBase;
        public float* QkvLive;
        public float* EngramLive;
        public float* Logits;
        public float* Scratch;
        public sbyte* QueryInt8;
        public sbyte* KeyCache;
        public sbyte* ValueCache;
        public int* EngramRows;
        public int* AttnArrivals;
        public int* StealCursors;
        public float* GatePeaks;
        public float* MlpScratch;
        public float* MlpPrivate;
        public float* MlpBack;
        public float* StreamPrivate;
        public int MlpPrivateStride;
        public ProbeHead* Confidence;
        public float* PoolMax;
        public float* PoolSum;
        public float* PoolAcc;
        public float* PoolCells;
        public CrossWeights* CrossLayers;
        public CrossMemory Cross;
        public float* Alignment;
        public float* CaptureBuffer;
        public int AlignmentFromLayer;
        public int ProjectionBits;
    }

    DecodeJob BuildTeamJob(int count, int position, bool wantLogits) => BuildTeamJob(count, position, wantLogits, pool.Members);

    DecodeJob BuildTeamJob(int count, int position, bool wantLogits, int members) => new DecodeJob
    {
        Barrier = barrier,
        Clock = clock,
        ProjectionBits = model.ProjectionBits,
        Members = members,
        Count = count,
        Position = position,
        Capacity = capacity,
        HistoryPerLayer = historyPerLayer,
        WantLogits = wantLogits ? 1 : 0,
        Geometry = g,
        Blocks = blockTable,
        Sites = siteTable,
        Hyper = model.Hyper,
        Embedding = model.Embedding,
        FinalNorm = model.FinalNorm,
        StreamAct = streamAct,
        DimAct = dimAct,
        HeadAct = headAct,
        Stream = stream,
        Next = nextStream,
        Normed = normalizedStream,
        Input = input,
        Residual = residual,
        Quantized = quantizedInput,
        QRaw = qRaw,
        KRaw = kRaw,
        VRaw = vRaw,
        QConv = qConv,
        KConv = kConv,
        VConv = vConv,
        GateOut = gateOut,
        AttnOut = attnOut,
        AttnProj = attnProj,
        EngramInput = engramInput,
        EngramKey = engramKey,
        EngramConv = engramConv,
        EngramValueBuffer = engramValueBuffer,
        QueryScale = queryScale,
        KeyScale = keyScale,
        ValueScale = valueScale,
        RopeCos = ropeCos,
        RopeSin = ropeSin,
        ResidualMix = residualMix,
        PostGate = postGate,
        PreOut = preOut,
        PostOut = postOut,
        ResOut = resOut,
        AttnPartials = attnPartials,
        AttnArrivals = attnArrivals,
        StealCursors = stealCursors,
        GatePeaks = gatePeaks,
        QkvBase = historyPending ? snapshot + (qkvHistory - state) : qkvHistory,
        EngramBase = historyPending ? snapshot + (engramHistory - state) : engramHistory,
        QkvLive = qkvHistory,
        EngramLive = engramHistory,
        Logits = logits,
        Scratch = scratch,
        QueryInt8 = queryInt8,
        KeyCache = keyCache,
        ValueCache = valueCache,
        EngramRows = engramRows,
        MlpScratch = mlpScratch,
        MlpPrivate = mlpPrivate,
        MlpBack = mlpBack,
        StreamPrivate = streamPrivate,
        MlpPrivateStride = mlpPrivateStride,
        Confidence = pooling ? model.Confidence : null,
        PoolMax = poolMax,
        PoolSum = poolSum,
        PoolAcc = poolAcc,
        PoolCells = poolCells,
        CrossLayers = cross.Frames > 0 ? model.Audio->Cross : null,
        Cross = cross,
        Alignment = Alignment,
        CaptureBuffer = captureBuffer,
        AlignmentFromLayer = AlignmentFromLayer,
    };

    static void RunSidecarDecodeTeam(void* context, int member) =>
        ((delegate* unmanaged[Cdecl]<void*, int, void>)(void*)Kernels.SidecarDecodeTeam)(context, member);

    static void RunSidecarPrefillTeam(void* context, int member) =>
        ((delegate* unmanaged[Cdecl]<void*, int, void>)(void*)Kernels.SidecarPrefillTeam)(context, member);

    void RunTokenTeam(int position, bool wantLogits)
    {
        var members = pool.TeamMembers;
        var job = BuildTeamJob(1, position, wantLogits, members);
        clock.PoolRun();
        var useSidecar = typeof(TClock) == typeof(NoClock) && (void*)Kernels.SidecarDecodeTeam != null && Kernels.Provider == "net10-unmanaged";
        pool.RunAdaptiveTeam(useSidecar ? &RunSidecarDecodeTeam : &ExecuteDecodeTeam, Unsafe.AsPointer(ref job), barrier, members);
        if ((g.Layers & 1) != 0)
        {
            var swap = stream;
            stream = nextStream;
            nextStream = swap;
        }
    }

    void RunBatchTeam(int position, int count, bool wantLogits)
    {
        var members = pool.SettledTeamMembers;
        var job = BuildTeamJob(count, position, wantLogits, members);
        clock.PoolRun();
        var useSidecar = typeof(TClock) == typeof(NoClock) && (void*)Kernels.SidecarPrefillTeam != null && Kernels.Provider == "net10-unmanaged";
        pool.RunTeam(useSidecar ? &RunSidecarPrefillTeam : &ExecutePrefillTeam, Unsafe.AsPointer(ref job), barrier, members);
        if ((g.Layers & 1) != 0)
        {
            var swap = stream;
            stream = nextStream;
            nextStream = swap;
        }
    }

    internal static void ExecutePrefillTeam(void* context, int member)
    {
        ref var job = ref Unsafe.AsRef<DecodeJob>(context);
        var members = job.Members;
        var g = job.Geometry;
        var layers = g.Layers;
        var dim = g.Dim;
        var lj = new LayerJob
        {
            Barrier = job.Barrier,
            Clock = job.Clock,
            ProjectionBits = job.ProjectionBits,
            Members = members,
            Count = job.Count,
            Position = job.Position,
            Capacity = job.Capacity,
            Geometry = g,
            Hyper = job.Hyper,
            StreamAct = job.StreamAct,
            DimAct = job.DimAct,
            Normed = job.Normed,
            Input = job.Input,
            Residual = job.Residual,
            Quantized = job.Quantized,
            QRaw = job.QRaw,
            KRaw = job.KRaw,
            VRaw = job.VRaw,
            QConv = job.QConv,
            KConv = job.KConv,
            VConv = job.VConv,
            GateOut = job.GateOut,
            AttnOut = job.AttnOut,
            AttnProj = job.AttnProj,
            EngramInput = job.EngramInput,
            EngramKey = job.EngramKey,
            EngramConv = job.EngramConv,
            EngramValueBuffer = job.EngramValueBuffer,
            QueryScale = job.QueryScale,
            KeyScale = job.KeyScale,
            ValueScale = job.ValueScale,
            RopeCos = job.RopeCos,
            RopeSin = job.RopeSin,
            ResidualMix = job.ResidualMix,
            PostGate = job.PostGate,
            PreOut = job.PreOut,
            PostOut = job.PostOut,
            ResOut = job.ResOut,
            AttnPartials = job.AttnPartials,
            QkvBase = job.QkvBase,
            EngramBase = job.EngramBase,
            QkvLive = job.QkvLive,
            EngramLive = job.EngramLive,
            QueryInt8 = job.QueryInt8,
            KeyCache = job.KeyCache,
            ValueCache = job.ValueCache,
            EngramRows = job.EngramRows,
            AttnArrivals = job.AttnArrivals,
            MlpScratch = job.MlpScratch,
        };
        for (var l = 0; l < layers; l++)
        {
            var site = g.SiteOf(l);
            var sIdx = site >= 0 ? site : 0;
            lj.Layer = l;
            lj.Lane = l % Lanes;
            lj.HasEngram = site >= 0 ? 1 : 0;
            lj.Weights = job.Blocks[l];
            if (site >= 0) lj.Engram = job.Sites[site];
            lj.Stream = (l & 1) == 0 ? job.Stream : job.Next;
            lj.Next = (l & 1) == 0 ? job.Next : job.Stream;
            lj.QkvBase = job.QkvBase + (long)l * job.HistoryPerLayer;
            lj.EngramBase = job.EngramBase + (long)sIdx * EngramHistory * dim;
            lj.QkvLive = job.QkvLive + (long)l * job.HistoryPerLayer;
            lj.EngramLive = job.EngramLive + (long)sIdx * EngramHistory * dim;
            lj.Mlp = &job.Blocks[l].Mlp;
            if (job.Confidence != null)
            {
                if (l == 0) PoolCells(job.Confidence, lj.Stream, Lanes * dim, 0, job.Count, member, members, job.PoolMax, job.PoolSum, job.PoolAcc);
                else PoolCells(job.Confidence, job.PoolCells, dim, l, job.Count, member, members, job.PoolMax, job.PoolSum, job.PoolAcc);
            }
            ExecuteLayerBody(in lj, member, members, job.StealCursors);
            if (job.Confidence != null) MixCells(lj.Next, job.PoolCells, job.Count, dim, member, members);
            Pool.Barrier(lj.Barrier);
        }
        var finalStream = (layers & 1) == 0 ? job.Stream : job.Next;
        if (job.Confidence != null) PoolCells(job.Confidence, job.PoolCells, dim, layers, job.Count, member, members, job.PoolMax, job.PoolSum, job.PoolAcc);
        if (job.WantLogits != 0)
        {
            if (member == 0)
            {
                PrepareHeadVectors(finalStream + (long)(job.Count - 1) * Lanes * dim, job.FinalNorm, dim, job.Scratch, job.HeadAct);
                job.StealCursors[80] = 0;
            }
            Pool.Barrier(job.Barrier);
            var head = new MatMulBatch(job.HeadAct, 1);
            head.Add(job.Embedding, job.Logits, job.Embedding.Rows);
            MatMulBatch.RunSteal(&head, job.StealCursors + 80, member, members);
            if (member == 0) job.Clock.Lap(Stage.Logits);
        }
    }

    static void PrepareHeadVectors(float* s, float* finalNorm, int dim, float* scratch, in Activations headAct)
    {
        var mean = scratch;
        Ops.Mix4(s, dim, 0.25f, 0.25f, 0.25f, 0.25f, mean);
        var normalized = scratch + dim;
        Ops.ZeroCenteredRms(mean, finalNorm, dim, normalized);
        Quant.FakeA8(normalized, dim);
        Quant.Prepare(normalized, 1, dim, 4, headAct);
    }

    internal static void ExecuteDecodeTeam(void* context, int member)
    {
        ref var job = ref Unsafe.AsRef<DecodeJob>(context);
        var members = job.Members;
        const int lead = 0;
        var g = job.Geometry;
        var dim = g.Dim;
        var layers = g.Layers;
        var streamWidth = Lanes * dim;
        var hpre = stackalloc float[Lanes];
        var mixLogits = stackalloc float[Lanes * Lanes];
        var unitA = stackalloc float[dim];
        var unitB = stackalloc float[dim];
        var tileStride = Math.Max(128, 4 * g.HadaCols);
        var tileScratch = (float*)(((nuint)(job.MlpScratch + HadamardMlp.ScratchFloats(dim, g.HadaRows * g.HadaCols)) + 31) & ~(nuint)31) + member * tileStride;
#if NEEDLE_SIMD
        var simdAttnGate = (Simd.UseNeon || (Simd.UseAvx && (void*)Kernels.Dispatch.Prepare == null && (void*)Kernels.Dispatch.GateFakeA8 == null)) && g.OutputWidth == g.Heads * g.VDim;
        var parallelPool = members > 1 && job.Confidence != null;
        var parallelMlp = members > 1 && HadamardMlp.CanSplit(g.HadaRows, g.HadaCols);
        var splitPrepare = members > 1 && Quant.CanSplitRmsFakeA8 && (parallelMlp || Simd.UseNeon);
#else
        var parallelPool = members > 1 && job.Confidence != null;
        var parallelMlp = false;
        const bool splitPrepare = false;
#endif
        var splitHyper = members > 1;
        var privateStream = job.StreamPrivate + (long)member * streamWidth;
        if (job.Confidence != null && !parallelPool && member == lead)
            PoolRow(ref job, job.Stream, 0, true);
        for (var l = 0; l < layers; l++)
        {
            var w = job.Blocks + l;
            var s = (l & 1) == 0 ? job.Stream : job.Next;
            var next = (l & 1) == 0 ? job.Next : job.Stream;
            var qkvBase = job.QkvBase + (long)l * job.HistoryPerLayer;
            var qkvLive = job.QkvLive + (long)l * job.HistoryPerLayer;
            var site = g.SiteOf(l);
            var hasEngram = site >= 0;
            if (splitHyper)
            {
#if NEEDLE_SIMD
                if (splitPrepare)
                {
                    if (!parallelMlp && l > 0) Pool.Barrier(job.Barrier);
                    var source = l == 0 || member == lead || !parallelMlp ? s : privateStream;
                    Ops.RmsStats(source, streamWidth, out var inverse, out var rawPeak);
                    var act = job.StreamAct.Slice(0);
                    Shard(act.Groups, member, members, out var firstGroup, out var groupCount);
                    Quant.PrepareFakeGroupsRange(source, rawPeak * inverse, inverse, 4, act, firstGroup, firstGroup + groupCount);
                }
                else
#endif
                if (member == lead) Quant.PrepareRmsFakeA8(s, job.Normed, streamWidth, 4, job.StreamAct.Slice(0));
                if (member == lead) job.Clock.Lap(Stage.HyperPrepare);
                Pool.Barrier(job.Barrier);
                var phiShard = new MatMulBatch(job.StreamAct, 1);
                phiShard.Add(job.Hyper.PhiPre.Slice(l * Lanes, Lanes), job.PreOut, Lanes);
                phiShard.Add(job.Hyper.PhiPost.Slice(l * Lanes, Lanes), job.PostOut, Lanes);
                phiShard.Add(job.Hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), job.ResOut, Lanes * Lanes);
                MatMulBatch.RunShard(&phiShard, member, members);
                if (member == lead) job.Clock.Lap(Stage.HyperPhi);
                Pool.Barrier(job.Barrier);
                if (member == lead)
                {
                    job.StealCursors[0] = 0;
                    job.StealCursors[16] = 0;
                    job.StealCursors[32] = 0;
                    job.StealCursors[48] = 0;
                    job.StealCursors[64] = 0;
                    job.StealCursors[96] = 0;
                    job.StealCursors[112] = 0;
                    PrepareMixAndPrep(w, ref job, l, site, hasEngram, s, hpre, mixLogits);
                }
            }
            else if (member == lead)
            {
                job.StealCursors[0] = 0;
                job.StealCursors[16] = 0;
                job.StealCursors[32] = 0;
                job.StealCursors[48] = 0;
                job.StealCursors[64] = 0;
                job.StealCursors[96] = 0;
                job.StealCursors[112] = 0;
                Quant.PrepareRmsFakeA8(s, job.Normed, streamWidth, 4, job.StreamAct.Slice(0));
                job.Clock.Lap(Stage.HyperPrepare);

#if NEEDLE_SIMD
                if (Simd.UseAvx && (void*)Kernels.Dispatch.MatMulRows == null)
                {
                    Gemv.RowsPhi(
                        job.Hyper.PhiPre.Slice(l * Lanes, Lanes), job.PreOut,
                        job.Hyper.PhiPost.Slice(l * Lanes, Lanes), job.PostOut,
                        job.Hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), job.ResOut,
                        job.StreamAct);
                }
                else
#endif
                {
                    var phi = new MatMulBatch(job.StreamAct, 1);
                    phi.Add(job.Hyper.PhiPre.Slice(l * Lanes, Lanes), job.PreOut, Lanes);
                    phi.Add(job.Hyper.PhiPost.Slice(l * Lanes, Lanes), job.PostOut, Lanes);
                    phi.Add(job.Hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), job.ResOut, Lanes * Lanes);
                    MatMulBatch.RunShard(&phi, 0, 1);
                }
                job.Clock.Lap(Stage.HyperPhi);
                PrepareMixAndPrep(w, ref job, l, site, hasEngram, s, hpre, mixLogits);
            }
            Pool.Barrier(job.Barrier);
            if (hasEngram)
            {
                var engram = job.Sites + site;
                var eb = new MatMulBatch(job.DimAct, 1);
                eb.Add(engram->Key, job.EngramKey, dim);
                eb.Add(engram->Value, job.EngramValueBuffer + EngramHistory * dim, dim);
                MatMulBatch.RunSteal(&eb, job.StealCursors, member, members);
                Pool.Barrier(job.Barrier);
                if (member == lead)
                {
                    var o = job.EngramConv;
                    Ops.Zero(o, dim);
                    for (var j = 0; j < EngramTaps; j++)
                        Ops.MultiplyAccumulate(o, engram->Taps + j * dim, job.EngramValueBuffer + (long)(EngramHistory - j * g.EngramDilation) * dim, dim);
                    Buffer.MemoryCopy(job.EngramValueBuffer + dim, job.EngramLive + (long)site * EngramHistory * dim, EngramHistory * dim * 4, EngramHistory * dim * 4);
                    Ops.RmsUnit(job.Input, dim, unitA);
                    Ops.RmsUnit(job.EngramKey, dim, unitB);
                    var alpha = Ops.Sigmoid(Ops.Dot(unitA, unitB, dim) * (1f / MathF.Sqrt(dim)));
                    Ops.AddScaled(job.Residual, o, alpha, dim);
                    job.Clock.Lap(Stage.Engram);
                    Quant.PrepareCenteredRmsFakeA8(job.Residual, w->NormIn, job.Quantized, dim, job.ProjectionBits, job.DimAct.Slice(0));
                    for (var kv = 0; kv < g.KvHeads; kv++) job.AttnArrivals[kv] = 0;
                    job.Clock.Lap(Stage.AttentionPrep);
                }
                Pool.Barrier(job.Barrier);
            }

            var qWidth = g.QueryWidth;
            var kWidth = g.KeyWidth;
            var vWidth = g.ValueWidth;
            var qkvg = new MatMulBatch(job.DimAct, 1);
            qkvg.Add(w->Q, job.QRaw + (ConvTaps - 1) * qWidth, qWidth);
            qkvg.Add(w->K, job.KRaw + (ConvTaps - 1) * kWidth, kWidth);
            qkvg.Add(w->V, job.VRaw + (ConvTaps - 1) * vWidth, vWidth);
            qkvg.Add(w->Gate, job.GateOut, g.OutputWidth);
            if (parallelPool && member == members - 1) PoolRow(ref job, s, l, l == 0);
            MatMulBatch.RunSteal(&qkvg, job.StealCursors + 16, member, members);
            if (member == lead) job.Clock.Lap(Stage.AttentionQkvg);
            Pool.Barrier(job.Barrier);

            TapsAndAttentionHeadsSingle(w, ref job, l, qkvBase, qkvLive, member, members);
            if (member == lead) job.Clock.Lap(Stage.AttentionPostProjection);
            Pool.Barrier(job.Barrier);

            var attnBatch = new AttentionBatch
            {
                Queries = job.QueryInt8,
                QueryScales = job.QueryScale,
                Keys = job.KeyCache + (long)l * job.Capacity * kWidth,
                KeyScales = job.KeyScale + (long)l * job.Capacity * g.KvHeads,
                Values = job.ValueCache + (long)l * job.Capacity * vWidth,
                ValueScales = job.ValueScale + (long)l * job.Capacity * g.KvHeads,
                Output = job.AttnOut,
                Heads = g.Heads,
                KvHeads = g.KvHeads,
                QkDim = g.QkDim,
                VDim = g.VDim,
                Position = job.Position,
                Window = g.IsGlobal(l) ? 0 : g.SlidingWindow,
                Capacity = job.Capacity,
            };
#if NEEDLE_SIMD
            if (simdAttnGate)
            {
                attnBatch.Gate = job.GateOut;
                attnBatch.GatePeaks = job.GatePeaks;
            }
#endif
            attnBatch.Plan(members, 1, job.AttnPartials, job.AttnArrivals);
            RunAttentionTasks(&attnBatch, job.StealCursors + 96, member, members);
            if (member == lead) job.Clock.Lap(Stage.AttentionCore);
            Pool.Barrier(job.Barrier);

#if NEEDLE_SIMD
            if (simdAttnGate)
            {
                var peak = 0f;
                for (var h = 0; h < g.Heads; h++) peak = MathF.Max(peak, job.GatePeaks[h * 16]);
                Shard(job.DimAct.Groups, member, members, out var firstGroup, out var groupCount);
                Quant.PrepareFakeGroupsRange(job.AttnOut, peak, 1f, job.ProjectionBits, job.DimAct.Slice(0), firstGroup, firstGroup + groupCount);
                if (member == lead) job.Clock.Lap(Stage.AttentionGate);
            }
            else
#endif
            if (member == lead)
            {
                Quant.PrepareGateFakeA8(job.AttnOut, job.GateOut, g.OutputWidth, job.ProjectionBits, job.DimAct.Slice(0));
                job.Clock.Lap(Stage.AttentionGate);
            }
            Pool.Barrier(job.Barrier);

            var outBatch = new MatMulBatch(job.DimAct, 1);
            outBatch.Add(w->Out, job.AttnProj, dim);
            MatMulBatch.RunSteal(&outBatch, job.StealCursors + 32, member, members);
            if (member == lead) job.Clock.Lap(Stage.AttentionOut);
            Pool.Barrier(job.Barrier);

            if (job.Cross.Frames > 0)
            {
                var c = job.CrossLayers + l;
                var frames = job.Cross.Frames;
                if (member == lead)
                {
                    Ops.PostNormAdd(job.Residual, job.AttnProj, w->PostNorm, w->AttnGate, dim);
                    job.Clock.Lap(Stage.AttentionPostNorm);
                    Quant.PrepareCenteredRmsFakeA8(job.Residual, c->Norm, job.Quantized, dim, job.ProjectionBits, job.DimAct.Slice(0));
                }
                Pool.Barrier(job.Barrier);
                var crossQGate = new MatMulBatch(job.DimAct, 1);
                crossQGate.Add(c->Q, job.QConv, g.Heads * g.QkDim);
                crossQGate.Add(c->Gate, job.GateOut, g.OutputWidth);
                MatMulBatch.RunSteal(&crossQGate, job.StealCursors + 48, member, members);
                Pool.Barrier(job.Barrier);
                Shard(g.Heads, member, members, out var cFirst, out var cCount);
                for (var h = cFirst; h < cFirst + cCount; h++)
                {
                    var q = job.QConv + h * g.QkDim;
                    Ops.ZeroCenteredRms(q, c->QNorm, g.QkDim, q);
                    job.QueryScale[h] = Quant.QuantizeInt8(q, g.QkDim, job.QueryInt8 + h * g.QkDim, job.DimAct.FourBitModel);
                }
                Pool.Barrier(job.Barrier);
                var capturing = job.Alignment != null && l >= job.AlignmentFromLayer;
                var crossBatch = new AttentionBatch
                {
                    Queries = job.QueryInt8,
                    QueryScales = job.QueryScale,
                    Keys = job.Cross.Keys + (long)l * frames * g.Heads * g.QkDim,
                    KeyScales = job.Cross.KeyScales + (long)l * frames * g.Heads,
                    Values = job.Cross.Values + (long)l * frames * g.Heads * g.VDim,
                    ValueScales = job.Cross.ValueScales + (long)l * frames * g.Heads,
                    Output = job.AttnOut,
                    Probabilities = capturing ? job.CaptureBuffer : null,
                    Heads = g.Heads,
                    KvHeads = g.Heads,
                    QkDim = g.QkDim,
                    VDim = g.VDim,
                    Position = 0,
                    Window = 0,
                    Capacity = Math.Max(frames, job.Capacity),
                    Frames = frames,
                };
#if NEEDLE_SIMD
                if (simdAttnGate)
                {
                    crossBatch.Gate = job.GateOut;
                    crossBatch.GatePeaks = job.GatePeaks;
                }
#endif
                crossBatch.Plan(members, 1, job.AttnPartials, job.AttnArrivals);
                RunAttentionTasks(&crossBatch, job.StealCursors + 112, member, members);
                Pool.Barrier(job.Barrier);
                if (member == lead)
                {
                    if (capturing)
                    {
                        var share = 1f / (g.Heads * (layers - job.AlignmentFromLayer));
                        var dst = job.Alignment + (long)job.Position * frames;
                        for (var h = 0; h < g.Heads; h++)
                            Ops.AddScaled(dst, job.CaptureBuffer + h * frames, share, frames);
                    }
#if NEEDLE_SIMD
                    if (simdAttnGate)
                    {
                        var peak = 0f;
                        for (var h = 0; h < g.Heads; h++) peak = MathF.Max(peak, job.GatePeaks[h * 16]);
                        Quant.PrepareFakeGroupsRange(job.AttnOut, peak, 1f, job.ProjectionBits, job.DimAct.Slice(0), 0, job.DimAct.Groups);
                    }
                    else
#endif
                    {
                        Quant.PrepareGateFakeA8(job.AttnOut, job.GateOut, g.OutputWidth, job.ProjectionBits, job.DimAct.Slice(0));
                    }
                }
                Pool.Barrier(job.Barrier);
                var crossOut = new MatMulBatch(job.DimAct, 1);
                crossOut.Add(c->Out, job.AttnProj, dim);
                MatMulBatch.RunSteal(&crossOut, job.StealCursors + 64, member, members);
                Pool.Barrier(job.Barrier);
                if (member == lead)
                {
                    Ops.PostNormAdd(job.Residual, job.AttnProj, c->PostNorm, c->Mix, dim);
                    job.Clock.Lap(Stage.Cross);
                }
            }

            if (parallelMlp)
            {
                if (job.Cross.Frames > 0) Pool.Barrier(job.Barrier);
                MlpTeam(w, ref job, member, members, tileScratch);
                if (member == lead)
                {
                    Ops.CombineDiff4x4(s, dim, job.ResidualMix, job.Residual, job.Input, job.PostGate, next);
                    if (job.Confidence != null && (!parallelPool || (l == layers - 1 && job.WantLogits == 0)))
                        PoolRow(ref job, next, l + 1, false);
                    job.Clock.Lap(Stage.Combine);
                }
                else if (splitPrepare && l + 1 < layers)
                    Ops.CombineDiff4x4(s, dim, job.ResidualMix, job.Residual, job.Input, job.PostGate, privateStream);
            }
            else if (member == lead)
            {
                if (job.Cross.Frames == 0)
                {
                    Ops.PostNormAdd(job.Residual, job.AttnProj, w->PostNorm, w->AttnGate, dim);
                    job.Clock.Lap(Stage.AttentionPostNorm);
                }
                var mlp = new MlpBatch
                {
                    Weights = &w->Mlp,
                    PreNorm = w->PreHada,
                    PermA = job.Hyper.PermA,
                    PermB = job.Hyper.PermB,
                    Residual = job.Residual,
                    Dim = dim,
                    Rows = g.HadaRows,
                    Cols = g.HadaCols,
                    Scale = 1f,
                };
                HadamardMlp.Apply(&mlp, job.Residual, job.MlpScratch, tileScratch);
                job.Clock.Lap(Stage.Mlp);
                Ops.CombineDiff4x4(s, dim, job.ResidualMix, job.Residual, job.Input, job.PostGate, next);
                if (job.Confidence != null && (!parallelPool || (l == layers - 1 && job.WantLogits == 0)))
                    PoolRow(ref job, next, l + 1, false);
                job.Clock.Lap(Stage.Combine);
            }
        }
        if (job.WantLogits != 0)
        {
            if (member == lead)
            {
                var finalStream = (layers & 1) == 0 ? job.Stream : job.Next;
                PrepareHeadVectors(finalStream, job.FinalNorm, dim, job.Scratch, job.HeadAct);
                job.StealCursors[80] = 0;
            }
            Pool.Barrier(job.Barrier);
            if (parallelPool && member == members - 1)
                PoolRow(ref job, (layers & 1) == 0 ? job.Stream : job.Next, layers, false);
            var head = new MatMulBatch(job.HeadAct, 1);
            head.Add(job.Embedding, job.Logits, job.Embedding.Rows);
            MatMulBatch.RunSteal(&head, job.StealCursors + 80, member, members);
            if (member == lead) job.Clock.Lap(Stage.Logits);
        }
    }

    static void MlpTeam(LayerWeights* w, ref DecodeJob job, int member, int members, float* tileScratch)
    {
        var g = job.Geometry;
        var dim = g.Dim;
        var rows = g.HadaRows;
        var cols = g.HadaCols;
        var weightsMlp = &w->Mlp;
        var residual = job.MlpPrivate + (long)member * job.MlpPrivateStride;
        var scratch = residual + ((dim + 15) & ~15);
        Buffer.MemoryCopy(job.Residual, residual, dim * 4, dim * 4);
        if (job.Cross.Frames == 0)
        {
            Ops.PostNormAdd(residual, job.AttnProj, w->PostNorm, w->AttnGate, dim);
            if (member == 0) job.Clock.Lap(Stage.AttentionPostNorm);
        }
        var batch = new MlpBatch
        {
            Weights = weightsMlp,
            PreNorm = w->PreHada,
            PermA = job.Hyper.PermA,
            PermB = job.Hyper.PermB,
            Residual = residual,
            Dim = dim,
            Rows = rows,
            Cols = cols,
            Scale = 1f,
        };
#if NEEDLE_SIMD
        var sharedScratch = Simd.Wide && members == 4 && rows == 32 && cols == 32
            ? job.MlpPrivate + ((dim + 15) & ~15)
            : null;
#else
        float* sharedScratch = null;
#endif
        HadamardMlp.ApplyTeam(&batch, residual, job.Residual, scratch, job.MlpBack, tileScratch, job.Barrier, member, members, sharedScratch);
        if (member == 0) job.Clock.Lap(Stage.Mlp);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static void PrepareMixAndPrep(LayerWeights* w, ref DecodeJob job, int l, int site, bool hasEngram, float* s, float* hpre, float* mixLogits)
    {
        var g = job.Geometry;
        var dim = g.Dim;
        var lane = l % Lanes;
        for (var i = 0; i < Lanes; i++)
        {
            hpre[i] = Ops.Sigmoid(job.Hyper.APre[l] * job.PreOut[i] + job.Hyper.BPre[l * Lanes + i] + (i == lane ? 4f : -4f));
            job.PostGate[i] = 2f * Ops.Sigmoid(job.Hyper.APost[l] * job.PostOut[i] + job.Hyper.BPost[l * Lanes + i] + (i == lane ? 0f : -4f));
        }
        Ops.Mix4(s, dim, hpre[0], hpre[1], hpre[2], hpre[3], job.Input);
        for (var i = 0; i < Lanes * Lanes; i++) mixLogits[i] = job.Hyper.ARes[l] * job.ResOut[i] + job.Hyper.BRes[l * Lanes * Lanes + i];
        Ops.Sinkhorn4x4(mixLogits, job.ResidualMix);
        Buffer.MemoryCopy(job.Input, job.Residual, dim * 4, dim * 4);
        job.Clock.Lap(Stage.HyperMix);

        if (hasEngram)
        {
            var tables = g.EngramTables;
            var sub = g.EngramSub;
            var e = job.EngramInput;
            var engram = job.Sites + site;
            for (var table = 0; table < tables; table++)
            {
                var row = job.EngramRows[table];
                if (row < 0) Ops.Zero(e + table * sub, sub);
                else Quant.GatherRow(engram->Tables, row, e + table * sub);
            }
            Buffer.MemoryCopy(job.EngramBase + (long)site * EngramHistory * dim, job.EngramValueBuffer, EngramHistory * dim * 4, EngramHistory * dim * 4);
            Quant.FakeA8(e, dim);
            Quant.Prepare(e, 1, dim, job.ProjectionBits, job.DimAct.Slice(0));
        }
        else
        {
            job.Clock.Lap(Stage.Engram);
            Quant.PrepareCenteredRmsFakeA8(job.Residual, w->NormIn, job.Quantized, dim, job.ProjectionBits, job.DimAct.Slice(0));
            for (var kv = 0; kv < g.KvHeads; kv++) job.AttnArrivals[kv] = 0;
            job.Clock.Lap(Stage.AttentionPrep);
        }
    }

    static void PoolRow(ref DecodeJob job, float* s, int row, bool initial) =>
        PoolStream(job.Confidence, s, row, initial, job.PoolMax, job.PoolSum, job.PoolAcc);

    static void TapsHead(float* taps, int stride, float* h0, float* h1, float* h2, float* dst, float* live0, float* live1, int n)
    {
#if NEEDLE_SIMD
        if (Simd.UseNeon) { Neon.TapsHead(taps, stride, h0, h1, h2, dst, live0, live1, n); return; }
        if ((void*)Kernels.Dispatch.Taps3 == null && Simd.Enabled && !Simd.UseNeon && Avx.IsSupported && Fma.IsSupported)
        {
            for (var c = 0; c < n; c += 8)
            {
                var x2 = Avx.LoadVector256(h2 + c);
                var x1 = Avx.LoadVector256(h1 + c);
                var x0 = Avx.LoadVector256(h0 + c);
                var acc = Avx.Multiply(Avx.LoadVector256(taps + c), x2);
                acc = Fma.MultiplyAdd(Avx.LoadVector256(taps + stride + c), x1, acc);
                acc = Fma.MultiplyAdd(Avx.LoadVector256(taps + 2 * stride + c), x0, acc);
                Avx.Store(dst + c, acc);
                Avx.Store(live0 + c, x1);
                Avx.Store(live1 + c, x2);
            }
            return;
        }
#endif
        for (var c = 0; c < n; c++)
        {
            var x2 = h2[c];
            var x1 = h1[c];
            dst[c] = taps[c] * x2 + taps[stride + c] * x1 + taps[2 * stride + c] * h0[c];
            live0[c] = x1;
            live1[c] = x2;
        }
    }

    static void TapsAndAttentionHeadsSingle(LayerWeights* w, ref DecodeJob job, int l, float* qkvBase, float* qkvLive, int member, int members)
    {
        var g = job.Geometry;
        var heads = g.Heads;
        var kvHeads = g.KvHeads;
        var qkDim = g.QkDim;
        var vDim = g.VDim;
        var qWidth = g.QueryWidth;
        var kWidth = g.KeyWidth;
        var vWidth = g.ValueWidth;
        var half = qkDim / 2;
        var p = job.Position;
        var cos = job.RopeCos + (long)p * half;
        var sin = job.RopeSin + (long)p * half;
        var qHistory = qkvBase;
        var kHistory = qHistory + (ConvTaps - 1) * qWidth;
        var vHistory = kHistory + (ConvTaps - 1) * kWidth;
        var qLive = qkvLive;
        var kLive = qLive + (ConvTaps - 1) * qWidth;
        var vLive = kLive + (ConvTaps - 1) * kWidth;
        var layerKeys = job.KeyCache + (long)l * job.Capacity * kWidth;
        var layerValues = job.ValueCache + (long)l * job.Capacity * vWidth;
        var layerKeyScales = job.KeyScale + (long)l * job.Capacity * kvHeads;
        var layerValueScales = job.ValueScale + (long)l * job.Capacity * kvHeads;
        Shard(heads + 2 * kvHeads, member, members, out var first, out var count);
        for (var h = first; h < first + count; h++)
        {
            if (h < heads)
            {
                var off = h * qkDim;
                var q = job.QConv + off;
                TapsHead(w->QTaps + off, qWidth, qHistory + off, qHistory + qWidth + off, job.QRaw + 2 * qWidth + off, q, qLive + off, qLive + qWidth + off, qkDim);
                Ops.ZeroCenteredRms(q, w->QNorm, qkDim, q);
                Ops.Rope(q, 1, qkDim, cos, sin);
                job.QueryScale[h] = Quant.QuantizeInt8(q, qkDim, job.QueryInt8 + off, job.DimAct.FourBitModel);
            }
            else if (h < heads + kvHeads)
            {
                var k = h - heads;
                var kOff = k * qkDim;
                var kv = job.KConv + kOff;
                TapsHead(w->KTaps + kOff, kWidth, kHistory + kOff, kHistory + kWidth + kOff, job.KRaw + 2 * kWidth + kOff, kv, kLive + kOff, kLive + kWidth + kOff, qkDim);
                Ops.ZeroCenteredRms(kv, w->KNorm, qkDim, kv);
                Ops.Rope(kv, 1, qkDim, cos, sin);
                layerKeyScales[(long)p * kvHeads + k] = Quant.QuantizeInt8(kv, qkDim, layerKeys + (long)p * kWidth + kOff, job.DimAct.FourBitModel);
            }
            else
            {
                var k = h - heads - kvHeads;
                var vOff = k * vDim;
                var v = job.VConv + vOff;
                TapsHead(w->VTaps + vOff, vWidth, vHistory + vOff, vHistory + vWidth + vOff, job.VRaw + 2 * vWidth + vOff, v, vLive + vOff, vLive + vWidth + vOff, vDim);
                layerValueScales[(long)p * kvHeads + k] = Quant.QuantizeInt8(v, vDim, layerValues + (long)p * vWidth + vOff, job.DimAct.FourBitModel);
            }
        }
    }

    void RunLayerTeam(int l, int count, int position)
    {
        var site = g.SiteOf(l);
        var members = pool.SettledTeamMembers;
        var job = new LayerJob
        {
            Barrier = barrier,
            Clock = clock,
            ProjectionBits = model.ProjectionBits,
            Members = members,
            Layer = l,
            Lane = l % Lanes,
            Count = count,
            Position = position,
            Capacity = capacity,
            HasEngram = site >= 0 ? 1 : 0,
            Geometry = g,
            Weights = model.Blocks[l],
            Hyper = model.Hyper,
            StreamAct = streamAct,
            DimAct = dimAct,
            Stream = stream,
            Next = nextStream,
            Normed = normalizedStream,
            Input = input,
            Residual = residual,
            Quantized = quantizedInput,
            QRaw = qRaw,
            KRaw = kRaw,
            VRaw = vRaw,
            QConv = qConv,
            KConv = kConv,
            VConv = vConv,
            GateOut = gateOut,
            AttnOut = attnOut,
            AttnProj = attnProj,
            EngramInput = engramInput,
            EngramKey = engramKey,
            EngramConv = engramConv,
            EngramValueBuffer = engramValueBuffer,
            QueryScale = queryScale,
            KeyScale = keyScale,
            ValueScale = valueScale,
            RopeCos = ropeCos,
            RopeSin = ropeSin,
            ResidualMix = residualMix,
            PostGate = postGate,
            PreOut = preOut,
            PostOut = postOut,
            ResOut = resOut,
            AttnPartials = attnPartials,
            AttnArrivals = attnArrivals,
            QkvBase = (historyPending ? snapshot + (qkvHistory - state) : qkvHistory) + (long)l * historyPerLayer,
            EngramBase = (historyPending ? snapshot + (engramHistory - state) : engramHistory) + (long)(site >= 0 ? site : 0) * EngramHistory * dim,
            QkvLive = qkvHistory + (long)l * historyPerLayer,
            EngramLive = engramHistory + (long)(site >= 0 ? site : 0) * EngramHistory * dim,
            QueryInt8 = queryInt8,
            KeyCache = keyCache,
            ValueCache = valueCache,
            EngramRows = engramRows,
            Mlp = &model.Blocks[l].Mlp,
            MlpScratch = mlpScratch,
        };
        if (site >= 0) job.Engram = model.Sites[site];
        clock.PoolRun();
        pool.RunTeam(&ExecuteLayer, System.Runtime.CompilerServices.Unsafe.AsPointer(ref job), barrier, members);
        var swap = stream;
        stream = nextStream;
        nextStream = swap;
    }
    static void ExecuteLayer(void* context, int member)
    {
        ref var job = ref System.Runtime.CompilerServices.Unsafe.AsRef<LayerJob>(context);
        ExecuteLayerBody(in job, member, job.Members, null);
    }

    static void ExecuteLayerBody(in LayerJob job, int member, int members, int* stealCursors)
    {
        if (stealCursors != null && member == 0)
        {
            stealCursors[0] = 0;
            stealCursors[16] = 0;
            stealCursors[32] = 0;
            stealCursors[48] = 0;
            stealCursors[96] = 0;
        }
        HyperNorm(in job, member, members);
        Pool.Barrier(job.Barrier);
        HyperPhi(in job, member, members);
        Pool.Barrier(job.Barrier);
        HyperMix(in job, member, members);
        if (job.HasEngram != 0)
        {
            EngramGather(in job, member, members);
            Pool.Barrier(job.Barrier);
            EngramMatMul(in job, stealCursors, member, members);
            Pool.Barrier(job.Barrier);
            EngramBlend(in job, member, members);
        }
        if (member == 0) job.Clock.Lap(Stage.Engram);
        AttentionPrepare(in job, member, members);
        Pool.Barrier(job.Barrier);
        AttentionQkvg(in job, stealCursors != null ? stealCursors + 16 : null, member, members);
        Pool.Barrier(job.Barrier);
        TapsHistory(in job, member, members);
        AttentionHeads(in job, member, members);
        Pool.Barrier(job.Barrier);
        AttentionCore(in job, stealCursors != null ? stealCursors + 96 : null, member, members);
        Pool.Barrier(job.Barrier);
        AttentionGate(in job, member, members);
        Pool.Barrier(job.Barrier);
        AttentionOut(in job, stealCursors != null ? stealCursors + 32 : null, member, members);
        Pool.Barrier(job.Barrier);
        PostNorm(in job, member, members);
        if (stealCursors != null && members > 1 && job.Count >= members * 2) Pool.Barrier(job.Barrier);
        Mlp(in job, stealCursors != null ? stealCursors + 48 : null, member, members);
        if (stealCursors != null && members > 1 && job.Count >= members * 2) Pool.Barrier(job.Barrier);
        Combine(in job, member, members);
    }

    static void ParallelPrepare(TeamBarrier* barrier, float* source, int groups, int bits, in Activations act, int member, int members)
    {
        Pool.Barrier(barrier);
        Shard(groups, member, members, out var firstGroup, out var groupCount);
        Quant.PrepareGroups(source, firstGroup, groupCount, bits, act);
    }

    static void HyperNorm(in LayerJob job, int member, int members)
    {
        var streamWidth = Lanes * job.Geometry.Dim;
        if (job.Count == 1 && members > 1)
        {
            if (member == 0) Ops.RmsFakeA8(job.Stream, streamWidth, job.Normed);
            ParallelPrepare(job.Barrier, job.Normed, job.StreamAct.Groups, 4, job.StreamAct.Slice(0), member, members);
        }
        else
        {
            Shard(job.Count, member, members, out var first, out var count);
            for (var t = first; t < first + count; t++)
                Quant.PrepareRmsFakeA8(job.Stream + (long)t * streamWidth, job.Normed + (long)t * streamWidth, streamWidth, 4, job.StreamAct.Slice(t));
        }
        if (member == 0) job.Clock.Lap(Stage.HyperPrepare);
    }

    static void HyperPhi(in LayerJob job, int member, int members)
    {
        var batch = new MatMulBatch(job.StreamAct, job.Count);
        var l = job.Layer;
        batch.Add(job.Hyper.PhiPre.Slice(l * Lanes, Lanes), job.PreOut, Lanes);
        batch.Add(job.Hyper.PhiPost.Slice(l * Lanes, Lanes), job.PostOut, Lanes);
        batch.Add(job.Hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), job.ResOut, Lanes * Lanes);
        MatMulBatch.RunShard(&batch, member, members);
        if (member == 0) job.Clock.Lap(Stage.HyperPhi);
    }

    static void HyperMix(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        var lane = job.Lane;
        var l = job.Layer;
        var mixLogits = stackalloc float[Lanes * Lanes];
        var hpre = stackalloc float[Lanes];
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
        {
            var s = job.Stream + (long)t * Lanes * dim;
            var u = job.Input + (long)t * dim;
            for (var i = 0; i < Lanes; i++)
            {
                hpre[i] = Ops.Sigmoid(job.Hyper.APre[l] * job.PreOut[t * Lanes + i] + job.Hyper.BPre[l * Lanes + i] + (i == lane ? 4f : -4f));
                job.PostGate[t * Lanes + i] = 2f * Ops.Sigmoid(job.Hyper.APost[l] * job.PostOut[t * Lanes + i] + job.Hyper.BPost[l * Lanes + i] + (i == lane ? 0f : -4f));
            }
            Ops.Mix4(s, dim, hpre[0], hpre[1], hpre[2], hpre[3], u);
            for (var i = 0; i < Lanes * Lanes; i++) mixLogits[i] = job.Hyper.ARes[l] * job.ResOut[t * Lanes * Lanes + i] + job.Hyper.BRes[l * Lanes * Lanes + i];
            Ops.Sinkhorn4x4(mixLogits, job.ResidualMix + (long)t * Lanes * Lanes);
            Buffer.MemoryCopy(u, job.Residual + (long)t * dim, dim * 4, dim * 4);
        }
        if (member == 0) job.Clock.Lap(Stage.HyperMix);
    }

    static void EngramGather(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        var tables = job.Geometry.EngramTables;
        var sub = job.Geometry.EngramSub;
        if (job.Count == 1 && members > 1)
        {
            var e = job.EngramInput;
            Shard(tables + 1, member, members, out var firstTask, out var taskCount);
            for (var i = firstTask; i < firstTask + taskCount; i++)
            {
                if (i < tables)
                {
                    var row = job.EngramRows[i];
                    if (row < 0) Ops.Zero(e + i * sub, sub);
                    else Quant.GatherRow(job.Engram.Tables, row, e + i * sub);
                }
                else
                {
                    Buffer.MemoryCopy(job.EngramBase, job.EngramValueBuffer, EngramHistory * dim * 4, EngramHistory * dim * 4);
                }
            }
            Pool.Barrier(job.Barrier);
            if (member == 0) Quant.FakeA8(e, dim);
            ParallelPrepare(job.Barrier, e, job.DimAct.Groups, job.ProjectionBits, job.DimAct.Slice(0), member, members);
            return;
        }
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
        {
            var e = job.EngramInput + (long)t * dim;
            for (var table = 0; table < tables; table++)
            {
                var row = job.EngramRows[t * tables + table];
                if (row < 0) Ops.Zero(e + table * sub, sub);
                else Quant.GatherRow(job.Engram.Tables, row, e + table * sub);
            }
            Quant.FakeA8(e, dim);
            var slice = job.DimAct.Slice(t);
            Quant.Prepare(e, 1, dim, job.ProjectionBits, slice);
        }
        if (member == 0) Buffer.MemoryCopy(job.EngramBase, job.EngramValueBuffer, EngramHistory * dim * 4, EngramHistory * dim * 4);
    }

    static void EngramMatMul(in LayerJob job, int* cursor, int member, int members)
    {
        var batch = new MatMulBatch(job.DimAct, job.Count);
        batch.Add(job.Engram.Key, job.EngramKey, job.Geometry.Dim);
        batch.Add(job.Engram.Value, job.EngramValueBuffer + EngramHistory * job.Geometry.Dim, job.Geometry.Dim);
        MatMulBatch.RunSteal(&batch, cursor, member, members);
    }

    static void EngramBlend(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        var unitA = stackalloc float[dim];
        var unitB = stackalloc float[dim];
        var inverseRootDim = 1f / MathF.Sqrt(dim);
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
        {
            var o = job.EngramConv + (long)t * dim;
            Ops.Zero(o, dim);
            for (var j = 0; j < EngramTaps; j++)
                Ops.MultiplyAccumulate(o, job.Engram.Taps + j * dim, job.EngramValueBuffer + (long)(EngramHistory + t - j * job.Geometry.EngramDilation) * dim, dim);
        }
        if (member == 0) Buffer.MemoryCopy(job.EngramValueBuffer + (long)job.Count * dim, job.EngramLive, EngramHistory * dim * 4, EngramHistory * dim * 4);
        for (var t = first; t < first + count; t++)
        {
            var x = job.Input + (long)t * dim;
            Ops.RmsUnit(x, dim, unitA);
            Ops.RmsUnit(job.EngramKey + (long)t * dim, dim, unitB);
            var alpha = Ops.Sigmoid(Ops.Dot(unitA, unitB, dim) * inverseRootDim);
            Ops.AddScaled(job.Residual + (long)t * dim, job.EngramConv + (long)t * dim, alpha, dim);
        }
    }
    static void AttentionPrepare(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        var kvHeads = job.Geometry.KvHeads;
        if (job.Count == 1 && members > 1)
        {
            if (member == 0)
            {
                Ops.CenteredRmsFakeA8(job.Residual, job.Weights.NormIn, dim, job.Quantized);
                for (var g = 0; g < kvHeads; g++) job.AttnArrivals[g] = 0;
            }
            ParallelPrepare(job.Barrier, job.Quantized, job.DimAct.Groups, job.ProjectionBits, job.DimAct.Slice(0), member, members);
        }
        else
        {
            Shard(job.Count, member, members, out var first, out var count);
            for (var t = first; t < first + count; t++)
            {
                Quant.PrepareCenteredRmsFakeA8(job.Residual + (long)t * dim, job.Weights.NormIn, job.Quantized + (long)t * dim, dim, job.ProjectionBits, job.DimAct.Slice(t));
                for (var g = 0; g < kvHeads; g++) job.AttnArrivals[t * kvHeads + g] = 0;
            }
        }
        if (member == 0) job.Clock.Lap(Stage.AttentionPrep);
    }

    static void AttentionQkvg(in LayerJob job, int* cursor, int member, int members)
    {
        var qWidth = job.Geometry.QueryWidth;
        var kWidth = job.Geometry.KeyWidth;
        var vWidth = job.Geometry.ValueWidth;
        var batch = new MatMulBatch(job.DimAct, job.Count);
        batch.Add(job.Weights.Q, job.QRaw + (ConvTaps - 1) * qWidth, qWidth);
        batch.Add(job.Weights.K, job.KRaw + (ConvTaps - 1) * kWidth, kWidth);
        batch.Add(job.Weights.V, job.VRaw + (ConvTaps - 1) * vWidth, vWidth);
        batch.Add(job.Weights.Gate, job.GateOut, job.Geometry.OutputWidth);
        MatMulBatch.RunSteal(&batch, cursor, member, members);
        if (member == 0) job.Clock.Lap(Stage.AttentionQkvg);
    }

    static void TapsHistory(in LayerJob job, int member, int members)
    {
        var qWidth = job.Geometry.QueryWidth;
        var kWidth = job.Geometry.KeyWidth;
        var vWidth = job.Geometry.ValueWidth;
        var qHistory = job.QkvBase;
        var kHistory = qHistory + (ConvTaps - 1) * qWidth;
        var vHistory = kHistory + (ConvTaps - 1) * kWidth;
        var qLive = job.QkvLive;
        var kLive = qLive + (ConvTaps - 1) * qWidth;
        var vLive = kLive + (ConvTaps - 1) * kWidth;
        if (job.Count == 1 && members > 1)
        {
            var runV = members >= 3 ? 2 : 1;
            if (member == 0)
            {
                LoadHistory(qHistory, job.QRaw, qWidth);
                Ops.Taps3(job.Weights.QTaps, qWidth, job.QRaw + (long)(ConvTaps - 1) * qWidth, job.QConv);
                SaveHistory(qLive, job.QRaw, 1, qWidth);
            }
            if (member == 1)
            {
                LoadHistory(kHistory, job.KRaw, kWidth);
                Ops.Taps3(job.Weights.KTaps, kWidth, job.KRaw + (long)(ConvTaps - 1) * kWidth, job.KConv);
                SaveHistory(kLive, job.KRaw, 1, kWidth);
            }
            if (member == runV)
            {
                LoadHistory(vHistory, job.VRaw, vWidth);
                Ops.Taps3(job.Weights.VTaps, vWidth, job.VRaw + (long)(ConvTaps - 1) * vWidth, job.VConv);
                SaveHistory(vLive, job.VRaw, 1, vWidth);
            }
            Pool.Barrier(job.Barrier);
            return;
        }
        if (member == 0)
        {
            LoadHistory(qHistory, job.QRaw, qWidth);
            LoadHistory(kHistory, job.KRaw, kWidth);
            LoadHistory(vHistory, job.VRaw, vWidth);
        }
        Pool.Barrier(job.Barrier);
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
        {
            Ops.Taps3(job.Weights.QTaps, qWidth, job.QRaw + (long)(t + ConvTaps - 1) * qWidth, job.QConv + (long)t * qWidth);
            Ops.Taps3(job.Weights.KTaps, kWidth, job.KRaw + (long)(t + ConvTaps - 1) * kWidth, job.KConv + (long)t * kWidth);
            Ops.Taps3(job.Weights.VTaps, vWidth, job.VRaw + (long)(t + ConvTaps - 1) * vWidth, job.VConv + (long)t * vWidth);
        }
        Pool.Barrier(job.Barrier);
        if (member == 0)
        {
            SaveHistory(qLive, job.QRaw, job.Count, qWidth);
            SaveHistory(kLive, job.KRaw, job.Count, kWidth);
            SaveHistory(vLive, job.VRaw, job.Count, vWidth);
        }
    }

    static void AttentionHeads(in LayerJob job, int member, int members)
    {
        var heads = job.Geometry.Heads;
        var kvHeads = job.Geometry.KvHeads;
        var qkDim = job.Geometry.QkDim;
        var vDim = job.Geometry.VDim;
        var half = qkDim / 2;
        var layerKeys = job.KeyCache + (long)job.Layer * job.Capacity * job.Geometry.KeyWidth;
        var layerValues = job.ValueCache + (long)job.Layer * job.Capacity * job.Geometry.ValueWidth;
        var layerKeyScales = job.KeyScale + (long)job.Layer * job.Capacity * kvHeads;
        var layerValueScales = job.ValueScale + (long)job.Layer * job.Capacity * kvHeads;
        Shard(job.Count * (heads + kvHeads), member, members, out var first, out var count);
        for (var u = first; u < first + count; u++)
        {
            var t = u / (heads + kvHeads);
            var h = u % (heads + kvHeads);
            var p = job.Position + t;
            var cos = job.RopeCos + (long)p * half;
            var sin = job.RopeSin + (long)p * half;
            if (h < heads)
            {
                var q = job.QConv + ((long)t * heads + h) * qkDim;
                Ops.ZeroCenteredRms(q, job.Weights.QNorm, qkDim, q);
                Ops.Rope(q, 1, qkDim, cos, sin);
                job.QueryScale[(long)t * heads + h] = Quant.QuantizeInt8(q, qkDim, job.QueryInt8 + ((long)t * heads + h) * qkDim, job.DimAct.FourBitModel);
            }
            else
            {
                var k = h - heads;
                var kv = job.KConv + ((long)t * kvHeads + k) * qkDim;
                Ops.ZeroCenteredRms(kv, job.Weights.KNorm, qkDim, kv);
                Ops.Rope(kv, 1, qkDim, cos, sin);
                layerKeyScales[(long)p * kvHeads + k] = Quant.QuantizeInt8(kv, qkDim, layerKeys + ((long)p * kvHeads + k) * qkDim, job.DimAct.FourBitModel);
                var v = job.VConv + ((long)t * kvHeads + k) * vDim;
                layerValueScales[(long)p * kvHeads + k] = Quant.QuantizeInt8(v, vDim, layerValues + ((long)p * kvHeads + k) * vDim, job.DimAct.FourBitModel);
            }
        }
        if (member == 0) job.Clock.Lap(Stage.AttentionPostProjection);
    }

    static void RunAttentionTasks(AttentionBatch* batch, int* cursor, int member, int members)
    {
        var tasks = batch->TeamTasks;
        if (cursor != null && members > 1 && tasks > members)
        {
            AttentionBatch.RunTask(batch, member);
            while (true)
            {
                var t = members + (Interlocked.Increment(ref *cursor) - 1);
                if (t >= tasks) break;
                AttentionBatch.RunTask(batch, t);
            }
            return;
        }
        Shard(tasks, member, members, out var first, out var count);
        for (var i = first; i < first + count; i++) AttentionBatch.RunTask(batch, i);
    }

    static void AttentionCore(in LayerJob job, int* cursor, int member, int members)
    {
        var kvHeads = job.Geometry.KvHeads;
        var batch = new AttentionBatch
        {
            Queries = job.QueryInt8,
            QueryScales = job.QueryScale,
            Keys = job.KeyCache + (long)job.Layer * job.Capacity * job.Geometry.KeyWidth,
            KeyScales = job.KeyScale + (long)job.Layer * job.Capacity * kvHeads,
            Values = job.ValueCache + (long)job.Layer * job.Capacity * job.Geometry.ValueWidth,
            ValueScales = job.ValueScale + (long)job.Layer * job.Capacity * kvHeads,
            Output = job.AttnOut,
            Heads = job.Geometry.Heads,
            KvHeads = kvHeads,
            QkDim = job.Geometry.QkDim,
            VDim = job.Geometry.VDim,
            Position = job.Position,
            Window = job.Geometry.IsGlobal(job.Layer) ? 0 : job.Geometry.SlidingWindow,
            Capacity = job.Capacity,
            CausalRows = true,
        };
        batch.Plan(members, job.Count, job.AttnPartials, job.AttnArrivals);
        RunAttentionTasks(&batch, cursor, member, members);
        if (member == 0) job.Clock.Lap(Stage.AttentionCore);
    }

    static void AttentionGate(in LayerJob job, int member, int members)
    {
        var outWidth = job.Geometry.OutputWidth;
        if (job.Count == 1 && members > 1)
        {
            if (member == 0) Ops.GateFakeA8(job.AttnOut, job.GateOut, outWidth);
            ParallelPrepare(job.Barrier, job.AttnOut, outWidth / Cq.GroupSize, job.ProjectionBits, job.DimAct.Slice(0), member, members);
        }
        else
        {
            Shard(job.Count, member, members, out var first, out var count);
            for (var t = first; t < first + count; t++)
                Quant.PrepareGateFakeA8(job.AttnOut + (long)t * outWidth, job.GateOut + (long)t * outWidth, outWidth, job.ProjectionBits, job.DimAct.Slice(t));
        }
        if (member == 0) job.Clock.Lap(Stage.AttentionGate);
    }

    static void AttentionOut(in LayerJob job, int* cursor, int member, int members)
    {
        var batch = new MatMulBatch(job.DimAct, job.Count);
        batch.Add(job.Weights.Out, job.AttnProj, job.Geometry.Dim);
        MatMulBatch.RunSteal(&batch, cursor, member, members);
        if (member == 0) job.Clock.Lap(Stage.AttentionOut);
    }

    static void PostNorm(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
            Ops.PostNormAdd(job.Residual + (long)t * dim, job.AttnProj + (long)t * dim, job.Weights.PostNorm, job.Weights.AttnGate, dim);
        if (member == 0) job.Clock.Lap(Stage.AttentionPostNorm);
    }

    static void Mlp(in LayerJob job, int* cursor, int member, int members)
    {
        var batch = new MlpBatch
        {
            Weights = job.Mlp,
            PreNorm = job.Weights.PreHada,
            PermA = job.Hyper.PermA,
            PermB = job.Hyper.PermB,
            Residual = job.Residual,
            Dim = job.Geometry.Dim,
            Rows = job.Geometry.HadaRows,
            Cols = job.Geometry.HadaCols,
            Scale = 1f,
        };
        if (cursor != null && members > 1 && job.Count >= members * 2)
        {
            var baseOffset = members - 1;
            if (member < baseOffset) MlpBatch.RunToken(&batch, member);
            while (true)
            {
                var t = baseOffset + (Interlocked.Increment(ref *cursor) - 1);
                if (t >= job.Count) break;
                MlpBatch.RunToken(&batch, t);
            }
        }
        else
        {
            Shard(job.Count, member, members, out var first, out var count);
            for (var t = first; t < first + count; t++) MlpBatch.RunToken(&batch, t);
        }
        if (member == 0) job.Clock.Lap(Stage.Mlp);
    }

    static void Combine(in LayerJob job, int member, int members)
    {
        var dim = job.Geometry.Dim;
        Shard(job.Count, member, members, out var first, out var count);
        for (var t = first; t < first + count; t++)
        {
            var s = job.Stream + (long)t * Lanes * dim;
            var n = job.Next + (long)t * Lanes * dim;
            var x = job.Residual + (long)t * dim;
            var u = job.Input + (long)t * dim;
            var mix = job.ResidualMix + (long)t * Lanes * Lanes;
            Ops.CombineDiff4x4(s, dim, mix, x, u, job.PostGate + t * Lanes, n);
        }
        if (member == 0) job.Clock.Lap(Stage.Combine);
    }

    void RunLayerLegacy(int l, int count, int position)
    {
        ref readonly var w = ref model.Blocks[l];
        ref readonly var hyper = ref model.Hyper;
        var lane = l % Lanes;

        for (var t = 0; t < count; t++)
            Quant.PrepareRmsFakeA8(stream + (long)t * streamWidth, normalizedStream + (long)t * streamWidth, streamWidth, 4, streamAct.Slice(t));
        clock.Lap(Stage.HyperPrepare);
        Quant.MatMul(hyper.PhiPre.Slice(l * Lanes, Lanes), streamAct, count, preOut, Lanes);
        Quant.MatMul(hyper.PhiPost.Slice(l * Lanes, Lanes), streamAct, count, postOut, Lanes);
        Quant.MatMul(hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), streamAct, count, resOut, Lanes * Lanes);
        clock.Lap(Stage.HyperPhi);

        var mixLogits = stackalloc float[Lanes * Lanes];
        var hpre = stackalloc float[Lanes];
        for (var t = 0; t < count; t++)
        {
            var s = stream + (long)t * streamWidth;
            var u = input + (long)t * dim;
            for (var i = 0; i < Lanes; i++)
            {
                hpre[i] = Ops.Sigmoid(hyper.APre[l] * preOut[t * Lanes + i] + hyper.BPre[l * Lanes + i] + (i == lane ? 4f : -4f));
                postGate[t * Lanes + i] = 2f * Ops.Sigmoid(hyper.APost[l] * postOut[t * Lanes + i] + hyper.BPost[l * Lanes + i] + (i == lane ? 0f : -4f));
            }
            Ops.Mix4(s, dim, hpre[0], hpre[1], hpre[2], hpre[3], u);
            for (var i = 0; i < Lanes * Lanes; i++) mixLogits[i] = hyper.ARes[l] * resOut[t * Lanes * Lanes + i] + hyper.BRes[l * Lanes * Lanes + i];
            Sinkhorn.Normalize(mixLogits, residualMix + t * Lanes * Lanes);
            Buffer.MemoryCopy(u, residual + (long)t * dim, dim * 4, dim * 4);
        }
        clock.Lap(Stage.HyperMix);

        var site = g.SiteOf(l);
        if (site >= 0) ApplyEngram(site, count, position);
        clock.Lap(Stage.Engram);
        RunAttention(l, w, count, position);
        if (cross.Frames > 0) RunCross(l, count, position);
        RunMlp(l, count);
        clock.Lap(Stage.Mlp);

        for (var t = 0; t < count; t++)
        {
            var s = stream + (long)t * streamWidth;
            var n = nextStream + (long)t * streamWidth;
            var y = scratch;
            var x = residual + (long)t * dim;
            var u = input + (long)t * dim;
            Ops.Subtract(x, u, dim, y);
            var mix = residualMix + t * Lanes * Lanes;
            for (var i = 0; i < Lanes; i++)
                Ops.Combine4(s, dim, mix[i * 4], mix[i * 4 + 1], mix[i * 4 + 2], mix[i * 4 + 3], y, postGate[t * Lanes + i], n + i * dim);
        }
        clock.Lap(Stage.Combine);
        var swap = stream;
        stream = nextStream;
        nextStream = swap;
    }

    void ApplyEngram(int site, int count, int position)
    {
        var s = model.Sites[site];
        var sub = g.EngramSub;
        for (var t = 0; t < count; t++)
        {
            var e = engramInput + (long)t * dim;
            for (var table = 0; table < g.EngramTables; table++)
            {
                var row = engramRows[t * g.EngramTables + table];
                if (row < 0) Mem.Clear(e + table * sub, (nuint)sub * 4);
                else Quant.GatherRow(s.Tables, row, e + table * sub);
            }
            Quant.FakeA8(e, dim);
        }
        Quant.Prepare(engramInput, count, dim, model.ProjectionBits, dimAct);
        var history = engramHistory + (long)site * EngramHistory * dim;
        Buffer.MemoryCopy(HistoryRead(history), engramValueBuffer, EngramHistory * dim * 4, EngramHistory * dim * 4);
        var batch = new MatMulBatch(dimAct, count);
        batch.Add(s.Key, engramKey, dim);
        batch.Add(s.Value, engramValueBuffer + EngramHistory * dim, dim);
        clock.PoolRun();
        MatMulBatch.Run(pool, &batch);
        for (var t = 0; t < count; t++)
        {
            var o = engramConv + (long)t * dim;
            Ops.Zero(o, dim);
            for (var j = 0; j < EngramTaps; j++)
                Ops.MultiplyAccumulate(o, s.Taps + j * dim, engramValueBuffer + (long)(EngramHistory + t - j * g.EngramDilation) * dim, dim);
        }
        Buffer.MemoryCopy(engramValueBuffer + (long)count * dim, history, EngramHistory * dim * 4, EngramHistory * dim * 4);

        var unitA = scratch;
        var unitB = scratch + dim;
        var inverseRootDim = 1f / MathF.Sqrt(dim);
        for (var t = 0; t < count; t++)
        {
            var x = input + (long)t * dim;
            Ops.RmsUnit(x, dim, unitA);
            Ops.RmsUnit(engramKey + (long)t * dim, dim, unitB);
            var alpha = Ops.Sigmoid(Ops.Dot(unitA, unitB, dim) * inverseRootDim);
            var v = engramConv + (long)t * dim;
            Ops.AddScaled(residual + (long)t * dim, v, alpha, dim);
        }
    }

    void RunAttention(int l, in LayerWeights w, int count, int position)
    {
        var normalized = scratch;
        for (var t = 0; t < count; t++)
        {
            var r = quantizedInput + (long)t * dim;
            Ops.ZeroCenteredRms(residual + (long)t * dim, w.NormIn, dim, r);
            Quant.FakeA8(r, dim);
        }
        Quant.Prepare(quantizedInput, count, dim, model.ProjectionBits, dimAct);
        clock.Lap(Stage.AttentionPrep);

        var history = qkvHistory + (long)l * historyPerLayer;
        var qHistory = history;
        var kHistory = qHistory + (ConvTaps - 1) * qWidth;
        var vHistory = kHistory + (ConvTaps - 1) * kWidth;
        LoadHistory(HistoryRead(qHistory), qRaw, qWidth);
        LoadHistory(HistoryRead(kHistory), kRaw, kWidth);
        LoadHistory(HistoryRead(vHistory), vRaw, vWidth);
        var projections = new MatMulBatch(dimAct, count);
        projections.Add(w.Q, qRaw + (ConvTaps - 1) * qWidth, qWidth);
        projections.Add(w.K, kRaw + (ConvTaps - 1) * kWidth, kWidth);
        projections.Add(w.V, vRaw + (ConvTaps - 1) * vWidth, vWidth);
        projections.Add(w.Gate, gateOut, g.OutputWidth);
        clock.PoolRun();
        MatMulBatch.Run(pool, &projections);
        clock.Lap(Stage.AttentionQkvg);
        TapConvolve(qRaw, w.QTaps, qConv, count, qWidth);
        TapConvolve(kRaw, w.KTaps, kConv, count, kWidth);
        TapConvolve(vRaw, w.VTaps, vConv, count, vWidth);
        SaveHistory(qHistory, qRaw, count, qWidth);
        SaveHistory(kHistory, kRaw, count, kWidth);
        SaveHistory(vHistory, vRaw, count, vWidth);

        var half = g.QkDim / 2;
        var layerKeys = keyCache + (long)l * capacity * kWidth;
        var layerValues = valueCache + (long)l * capacity * vWidth;
        var layerKeyScales = keyScale + (long)l * capacity * g.KvHeads;
        var layerValueScales = valueScale + (long)l * capacity * g.KvHeads;
        for (var t = 0; t < count; t++)
        {
            var p = position + t;
            var q = qConv + (long)t * qWidth;
            var k = kConv + (long)t * kWidth;
            var v = vConv + (long)t * vWidth;
            for (var h = 0; h < g.Heads; h++) Ops.ZeroCenteredRms(q + h * g.QkDim, w.QNorm, g.QkDim, q + h * g.QkDim);
            for (var h = 0; h < g.KvHeads; h++) Ops.ZeroCenteredRms(k + h * g.QkDim, w.KNorm, g.QkDim, k + h * g.QkDim);
            Ops.Rope(q, g.Heads, g.QkDim, ropeCos + p * half, ropeSin + p * half);
            Ops.Rope(k, g.KvHeads, g.QkDim, ropeCos + p * half, ropeSin + p * half);
            for (var h = 0; h < g.Heads; h++)
                queryScale[t * g.Heads + h] = Quant.QuantizeInt8(q + h * g.QkDim, g.QkDim, queryInt8 + (long)t * qWidth + h * g.QkDim, dimAct.FourBitModel);
            for (var h = 0; h < g.KvHeads; h++)
            {
                layerKeyScales[(long)p * g.KvHeads + h] = Quant.QuantizeInt8(k + h * g.QkDim, g.QkDim, layerKeys + (long)p * kWidth + h * g.QkDim, dimAct.FourBitModel);
                layerValueScales[(long)p * g.KvHeads + h] = Quant.QuantizeInt8(v + h * g.VDim, g.VDim, layerValues + (long)p * vWidth + h * g.VDim, dimAct.FourBitModel);
            }
        }

        var attention = new AttentionBatch
        {
            Queries = queryInt8, QueryScales = queryScale, Keys = layerKeys, KeyScales = layerKeyScales,
            Values = layerValues, ValueScales = layerValueScales, Output = attnOut,
            Heads = g.Heads, KvHeads = g.KvHeads, QkDim = g.QkDim, VDim = g.VDim, Position = position,
            Window = g.IsGlobal(l) ? 0 : g.SlidingWindow, Capacity = capacity, CausalRows = true,
        };
        clock.Lap(Stage.AttentionPostProjection);
        clock.PoolRun();
        AttentionBatch.Run(pool, &attention, count, attnPartials, attnArrivals);
        clock.Lap(Stage.AttentionCore);

        for (var t = 0; t < count; t++)
            Quant.PrepareGateFakeA8(attnOut + (long)t * g.OutputWidth, gateOut + (long)t * g.OutputWidth, g.OutputWidth, model.ProjectionBits, dimAct.Slice(t));
        clock.Lap(Stage.AttentionGate);
        var output = new MatMulBatch(dimAct, count);
        output.Add(w.Out, attnProj, dim);
        clock.PoolRun();
        MatMulBatch.Run(pool, &output);
        clock.Lap(Stage.AttentionOut);
        for (var t = 0; t < count; t++)
            Ops.PostNormAdd(residual + (long)t * dim, attnProj + (long)t * dim, w.PostNorm, w.AttnGate, dim);
        clock.Lap(Stage.AttentionPostNorm);
    }

    void RunCross(int l, int count, int position)
    {
        var c = model.Audio->Cross + l;
        var heads = g.Heads;
        var frames = cross.Frames;
        for (var t = 0; t < count; t++)
            Quant.PrepareCenteredRmsFakeA8(residual + (long)t * dim, c->Norm, quantizedInput + (long)t * dim, dim, model.ProjectionBits, dimAct.Slice(t));
        var projections = new MatMulBatch(dimAct, count);
        projections.Add(c->Q, qConv, heads * g.QkDim);
        projections.Add(c->Gate, gateOut, g.OutputWidth);
        clock.PoolRun();
        MatMulBatch.Run(pool, &projections);
        for (var t = 0; t < count; t++)
            for (var h = 0; h < heads; h++)
            {
                var q = qConv + (long)t * heads * g.QkDim + h * g.QkDim;
                Ops.ZeroCenteredRms(q, c->QNorm, g.QkDim, q);
                queryScale[t * heads + h] = Quant.QuantizeInt8(q, g.QkDim, queryInt8 + (long)t * heads * g.QkDim + h * g.QkDim, dimAct.FourBitModel);
            }
        var attention = new AttentionBatch
        {
            Queries = queryInt8, QueryScales = queryScale,
            Keys = cross.Keys + (long)l * frames * heads * g.QkDim, KeyScales = cross.KeyScales + (long)l * frames * heads,
            Values = cross.Values + (long)l * frames * heads * g.VDim, ValueScales = cross.ValueScales + (long)l * frames * heads,
            Output = attnOut, Heads = heads, KvHeads = heads, QkDim = g.QkDim, VDim = g.VDim, Position = 0, Window = 0,
            Capacity = Math.Max(frames, capacity), Frames = frames,
        };
        var capturing = Alignment != null && l >= AlignmentFromLayer;
        if (capturing)
        {
            EnsureCaptureBuffer(frames);
            attention.Probabilities = captureBuffer;
        }
        clock.PoolRun();
        AttentionBatch.Run(pool, &attention, count);
        if (capturing)
        {
            var share = 1f / (heads * (g.Layers - AlignmentFromLayer));
            for (var t = 0; t < count; t++)
                for (var h = 0; h < heads; h++)
                    Ops.AddScaled(Alignment + (long)(position + t) * frames, captureBuffer + ((long)t * heads + h) * frames, share, frames);
        }
        for (var t = 0; t < count; t++)
            Quant.PrepareGateFakeA8(attnOut + (long)t * g.OutputWidth, gateOut + (long)t * g.OutputWidth, g.OutputWidth, model.ProjectionBits, dimAct.Slice(t));
        var output = new MatMulBatch(dimAct, count);
        output.Add(c->Out, attnProj, dim);
        clock.PoolRun();
        MatMulBatch.Run(pool, &output);
        for (var t = 0; t < count; t++)
            Ops.PostNormAdd(residual + (long)t * dim, attnProj + (long)t * dim, c->PostNorm, c->Mix, dim);
        clock.Lap(Stage.Cross);
    }

    void RunMlp(int layer, int count)
    {
        var batch = new MlpBatch
        {
            Weights = &(model.Blocks + layer)->Mlp,
            PreNorm = model.Blocks[layer].PreHada, PermA = model.Hyper.PermA, PermB = model.Hyper.PermB,
            Residual = residual, Dim = dim, Rows = g.HadaRows, Cols = g.HadaCols, Scale = 1f,
        };
        clock.PoolRun();
        MlpBatch.Run(pool, &batch, count);
    }

    static void LoadHistory(float* history, float* raw, int width) =>
        Buffer.MemoryCopy(history, raw, (ConvTaps - 1) * width * 4, (ConvTaps - 1) * width * 4);

    static void SaveHistory(float* history, float* raw, int count, int width) =>
        Buffer.MemoryCopy(raw + (long)count * width, history, (ConvTaps - 1) * width * 4, (ConvTaps - 1) * width * 4);

    static void TapConvolve(float* raw, float* taps, float* output, int count, int width)
    {
        for (var t = 0; t < count; t++)
        {
            var current = raw + (long)(t + ConvTaps - 1) * width;
            var o = output + (long)t * width;
            Ops.Taps3(taps, width, current, o);
        }
    }

    void ComputeLogits(int last) => ComputeLogitsAt(last);

    internal void ComputeLogitsAt(int row)
    {
        PrepareHead(row);
        var head = new MatMulBatch(headAct, 1);
        head.Add(model.Embedding, logits, model.Embedding.Rows);
        clock.PoolRun();
        MatMulBatch.Run(pool, &head);
        clock.Lap(Stage.Logits);
    }

    internal void RefreshLastLogits() => ComputeLogitsAt(lastForwardCount - 1);

    void PrepareHead(int last) =>
        PrepareHeadVectors(stream + (long)last * streamWidth, model.FinalNorm, dim, scratch, headAct);

    internal void LogitsForRows(int* rows, int count, float* destination) =>
        LogitsForRowsAt(lastForwardCount - 1, rows, count, destination);

    internal void LogitsForRowsAt(int row, int* rows, int count, float* destination) =>
        LogitsForBatchRow(row, rows, count, destination);

    unsafe struct SlotView
    {
        public float* State;
        public float* Snapshot;
        public sbyte* Keys;
        public sbyte* Values;
        public float* KeyScales;
        public float* ValueScales;
        public float* Cell;
        public int Length;
        public int Marked;
        public bool HistPending;
        public bool PoolPending;
    }

    float* EngramOf(float* @base) => @base + g.Layers * historyPerLayer;

    int* PrevOf(float* @base) => (int*)(EngramOf(@base) + g.SiteCount * EngramHistory * dim);

    float* PoolMaxOf(float* @base) => (float*)(PrevOf(@base) + 2);

    float* PoolSumOf(float* @base) => PoolMaxOf(@base) + poolRows;

    float* PoolAccOf(float* @base) => PoolSumOf(@base) + poolRows;

    float* QkvOf(float* @base, int layer) => @base + (long)layer * historyPerLayer;

    void ResetView(ref SlotView s)
    {
        Mem.Clear(s.State, stateBytes);
        var max = PoolMaxOf(s.State);
        for (var i = 0; i < poolRows; i++) max[i] = -1e30f;
        s.Length = 0;
        s.Marked = 0;
        s.HistPending = false;
        s.PoolPending = false;
    }

    void MarkView(ref SlotView s)
    {
        if (!s.HistPending) Buffer.MemoryCopy(s.State, s.Snapshot, historyBytes, historyBytes);
        var live = PrevOf(s.State);
        var snap = PrevOf(s.Snapshot);
        snap[0] = live[0];
        snap[1] = live[1];
        if (!s.PoolPending) Buffer.MemoryCopy(PoolMaxOf(s.State), PoolMaxOf(s.Snapshot), poolBytes, poolBytes);
        s.Marked = s.Length;
    }

    void RewindView(ref SlotView s)
    {
        var live = PrevOf(s.State);
        var snap = PrevOf(s.Snapshot);
        live[0] = snap[0];
        live[1] = snap[1];
        s.HistPending = true;
        s.PoolPending = poolRows > 0;
        s.Length = s.Marked;
    }

    internal int Slots => slotCount;

    internal int SlotCapacity => capacity;

    internal int SlotLength(int slot) => slotViews![slot].Length;

    internal int Vocab => model.Embedding.Rows;

    internal float* BatchLogitsRow(int compactRow) => batchLogits + (long)compactRow * model.Embedding.Rows;

    internal void ResetSlot(int slot)
    {
        ref var view = ref slotViews![slot];
        ResetView(ref view);
    }

    internal void CopyFirstPrefix(int slot)
    {
        ref var src = ref slotViews![0];
        ref var dst = ref slotViews[slot];
        int length = src.Marked;
        for (var l = 0; l < g.Layers; l++)
        {
            var offset = (long)l * capacity;
            CopyPrefix(src.Keys, dst.Keys, offset * kWidth, (long)length * kWidth);
            CopyPrefix(src.Values, dst.Values, offset * vWidth, (long)length * vWidth);
            CopyPrefix(src.KeyScales, dst.KeyScales, offset * g.KvHeads, (long)length * g.KvHeads);
            CopyPrefix(src.ValueScales, dst.ValueScales, offset * g.KvHeads, (long)length * g.KvHeads);
        }
        Buffer.MemoryCopy(src.Snapshot, dst.Snapshot, stateBytes, stateBytes);
        dst.Marked = length;
        RewindView(ref dst);
    }

    internal void MarkSlot(int slot)
    {
        ref var view = ref slotViews![slot];
        MarkView(ref view);
    }

    internal void RewindSlot(int slot)
    {
        ref var view = ref slotViews![slot];
        RewindView(ref view);
    }

    internal void FeedSlot(int slot, ReadOnlySpan<int> tokens, bool computeLogits = true)
    {
        ref var view = ref slotViews![slot];
        if (view.Length + tokens.Length > capacity) throw new InvalidOperationException("context capacity exceeded");
        var rowSlots = stackalloc int[chunk];
        var head = stackalloc int[1];
        fixed (int* all = tokens)
            for (var start = 0; start < tokens.Length; start += chunk)
            {
                var count = Math.Min(chunk, tokens.Length - start);
                var last = start + count == tokens.Length;
                for (var i = 0; i < count; i++) rowSlots[i] = slot;
                var heads = 0;
                if (last && computeLogits) { head[0] = count - 1; heads = 1; }
                ForwardBatch(all + start, rowSlots, count, head, heads);
            }
    }

    internal void ForwardBatch(int* tokens, int* rowSlots, int count, int* headRows, int headCount)
    {
        if (slotViews == null) throw new InvalidOperationException("batched decode needs an engine constructed with slots");
        if (count < 1 || count > chunk) throw new ArgumentOutOfRangeException(nameof(count));
        if (headCount < 0 || headCount > count) throw new ArgumentOutOfRangeException(nameof(headCount));
        if (cross.Frames > 0) throw new NotSupportedException("batched decode does not support cross attention");
        clock.Begin();
        for (var t = 0; t < count; t++)
        {
            Quant.GatherRow(model.Embedding, tokens[t], scratch);
            var row = stream + (long)t * streamWidth;
            Ops.AddScaled(scratch, scratch, embeddingScale - 1f, dim);
            for (var lane = 0; lane < Lanes; lane++) Buffer.MemoryCopy(scratch, row + lane * dim, dim * 4, dim * 4);
        }
        EngramHashRowsBatch(tokens, rowSlots, count, engramRows);
        clock.Lap(Stage.Embed);
        Observer?.Invoke(-1, new ReadOnlySpan<float>(stream, count * streamWidth));
        if (pooling) PoolTokensBatch(0, rowSlots, count, true);
        for (var layer = 0; layer < g.Layers; layer++)
        {
            RunLayerBatch(layer, rowSlots, count);
            Observer?.Invoke(layer, new ReadOnlySpan<float>(stream, count * streamWidth));
            if (pooling) PoolTokensBatch(layer + 1, rowSlots, count, false);
        }
        for (var rs = 0; rs < count;)
        {
            var slot = rowSlots[rs];
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == slot) rk++;
            ref var view = ref slotViews[slot];
            view.HistPending = false;
            view.PoolPending = false;
            var prev = PrevOf(view.State);
            if (rk > rs) { prev[0] = tokens[rk - 1]; prev[1] = tokens[rk]; }
            else { prev[0] = prev[1]; prev[1] = tokens[rk]; }
            view.Length += rk - rs + 1;
            rs = rk + 1;
        }
        if (headCount > 0)
        {
            for (var i = 0; i < headCount; i++)
                PrepareHeadVectors(stream + (long)headRows[i] * streamWidth, model.FinalNorm, dim, scratch, dimAct.Slice(i));
            var head = new MatMulBatch(dimAct, headCount);
            head.Add(model.Embedding, batchLogits, model.Embedding.Rows);
            clock.PoolRun();
            MatMulBatch.Run(pool, &head);
        }
        clock.Lap(Stage.Logits);
    }

    void RunLayerBatch(int l, int* rowSlots, int count)
    {
        ref readonly var w = ref model.Blocks[l];
        ref readonly var hyper = ref model.Hyper;
        var lane = l % Lanes;

        for (var t = 0; t < count; t++)
            Quant.PrepareRmsFakeA8(stream + (long)t * streamWidth, normalizedStream + (long)t * streamWidth, streamWidth, 4, streamAct.Slice(t));
        clock.Lap(Stage.HyperPrepare);
        Quant.MatMul(hyper.PhiPre.Slice(l * Lanes, Lanes), streamAct, count, preOut, Lanes);
        Quant.MatMul(hyper.PhiPost.Slice(l * Lanes, Lanes), streamAct, count, postOut, Lanes);
        Quant.MatMul(hyper.PhiRes.Slice(l * Lanes * Lanes, Lanes * Lanes), streamAct, count, resOut, Lanes * Lanes);
        clock.Lap(Stage.HyperPhi);

        var mixLogits = stackalloc float[Lanes * Lanes];
        var hpre = stackalloc float[Lanes];
        for (var t = 0; t < count; t++)
        {
            var s = stream + (long)t * streamWidth;
            var u = input + (long)t * dim;
            for (var i = 0; i < Lanes; i++)
            {
                hpre[i] = Ops.Sigmoid(hyper.APre[l] * preOut[t * Lanes + i] + hyper.BPre[l * Lanes + i] + (i == lane ? 4f : -4f));
                postGate[t * Lanes + i] = 2f * Ops.Sigmoid(hyper.APost[l] * postOut[t * Lanes + i] + hyper.BPost[l * Lanes + i] + (i == lane ? 0f : -4f));
            }
            Ops.Mix4(s, dim, hpre[0], hpre[1], hpre[2], hpre[3], u);
            for (var i = 0; i < Lanes * Lanes; i++) mixLogits[i] = hyper.ARes[l] * resOut[t * Lanes * Lanes + i] + hyper.BRes[l * Lanes * Lanes + i];
            Ops.Sinkhorn4x4(mixLogits, residualMix + t * Lanes * Lanes);
            Buffer.MemoryCopy(u, residual + (long)t * dim, dim * 4, dim * 4);
        }
        clock.Lap(Stage.HyperMix);

        var site = g.SiteOf(l);
        if (site >= 0) ApplyEngramBatch(site, rowSlots, count);
        clock.Lap(Stage.Engram);
        RunAttentionBatch(l, w, rowSlots, count);
        RunMlp(l, count);
        clock.Lap(Stage.Mlp);

        for (var t = 0; t < count; t++)
        {
            var s = stream + (long)t * streamWidth;
            var n = nextStream + (long)t * streamWidth;
            var x = residual + (long)t * dim;
            var u = input + (long)t * dim;
            var mix = residualMix + t * Lanes * Lanes;
            Ops.CombineDiff4x4(s, dim, mix, x, u, postGate + t * Lanes, n);
        }
        clock.Lap(Stage.Combine);
        var swap = stream;
        stream = nextStream;
        nextStream = swap;
    }
    void ApplyEngramBatch(int site, int* rowSlots, int count)
    {
        var s = model.Sites[site];
        var sub = g.EngramSub;
        for (var t = 0; t < count; t++)
        {
            var e = engramInput + (long)t * dim;
            for (var table = 0; table < g.EngramTables; table++)
            {
                var row = engramRows[t * g.EngramTables + table];
                if (row < 0) Mem.Clear(e + table * sub, (nuint)sub * 4);
                else Quant.GatherRow(s.Tables, row, e + table * sub);
            }
            Quant.FakeA8(e, dim);
        }
        Quant.Prepare(engramInput, count, dim, model.ProjectionBits, dimAct);
        var stage = batchEngramStage;
        var stride = EngramHistory + 1;
        for (var rs = 0; rs < count;)
        {
            var slot = rowSlots[rs];
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == slot) rk++;
            ref var view = ref slotViews![slot];
            var siteHistory = EngramOf(view.HistPending ? view.Snapshot : view.State) + (long)site * EngramHistory * dim;
            Buffer.MemoryCopy(siteHistory, stage + (long)rs * stride * dim, EngramHistory * dim * 4, EngramHistory * dim * 4);
            rs = rk + 1;
        }
        var batch = new MatMulBatch(dimAct, count);
        batch.Add(s.Key, engramKey, dim);
        batch.Add(s.Value, stage + EngramHistory * dim, stride * dim);
        clock.PoolRun();
        MatMulBatch.Run(pool, &batch);
        for (var rs = 0; rs < count;)
        {
            var slot = rowSlots[rs];
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == slot) rk++;
            for (var t = rs; t <= rk; t++)
            {
                var cur = stage + (long)t * stride * dim;
                if (t > rs) Buffer.MemoryCopy(cur - (long)stride * dim + dim, cur, EngramHistory * dim * 4, EngramHistory * dim * 4);
                var o = engramConv + (long)t * dim;
                Ops.Zero(o, dim);
                for (var j = 0; j < EngramTaps; j++)
                    Ops.MultiplyAccumulate(o, s.Taps + j * dim, cur + (long)(EngramHistory - j * g.EngramDilation) * dim, dim);
            }
            ref var view = ref slotViews![slot];
            Buffer.MemoryCopy(stage + ((long)rk * stride + 1) * dim, EngramOf(view.State) + (long)site * EngramHistory * dim, EngramHistory * dim * 4, EngramHistory * dim * 4);
            rs = rk + 1;
        }

        var unitA = scratch;
        var unitB = scratch + dim;
        var inverseRootDim = 1f / MathF.Sqrt(dim);
        for (var t = 0; t < count; t++)
        {
            var x = input + (long)t * dim;
            Ops.RmsUnit(x, dim, unitA);
            Ops.RmsUnit(engramKey + (long)t * dim, dim, unitB);
            var alpha = Ops.Sigmoid(Ops.Dot(unitA, unitB, dim) * inverseRootDim);
            var v = engramConv + (long)t * dim;
            Ops.AddScaled(residual + (long)t * dim, v, alpha, dim);
        }
    }

    static void ChainTriple(float* triple, int t, int k, float* slotHist, int width)
    {
        var cur = triple + (long)t * 3 * width;
        var second = k >= 2 ? triple + (long)(t - 2) * 3 * width + 2 * width : slotHist + width;
        var first = triple + (long)(t - 1) * 3 * width + 2 * width;
        Buffer.MemoryCopy(second, cur, width * 4, width * 4);
        Buffer.MemoryCopy(first, cur + width, width * 4, width * 4);
    }

    static void RunSlotAttention(void* context, int task)
    {
        var plan = (AttentionBatch*)context;
        while (task >= plan->TeamTasks)
        {
            task -= plan->TeamTasks;
            plan++;
        }
        AttentionBatch.RunTask(plan, task);
    }

    void RunAttentionBatch(int l, in LayerWeights w, int* rowSlots, int count)
    {
        for (var t = 0; t < count; t++)
            Quant.PrepareCenteredRmsFakeA8(residual + (long)t * dim, w.NormIn, quantizedInput + (long)t * dim, dim, model.ProjectionBits, dimAct.Slice(t));
        clock.Lap(Stage.AttentionPrep);

        for (var rs = 0; rs < count;)
        {
            var slot = rowSlots[rs];
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == slot) rk++;
            ref var view = ref slotViews![slot];
            var read = view.HistPending ? QkvOf(view.Snapshot, l) : QkvOf(view.State, l);
            Buffer.MemoryCopy(read, batchQ + (long)rs * 3 * qWidth, (ConvTaps - 1) * qWidth * 4, (ConvTaps - 1) * qWidth * 4);
            Buffer.MemoryCopy(read + (ConvTaps - 1) * qWidth, batchK + (long)rs * 3 * kWidth, (ConvTaps - 1) * kWidth * 4, (ConvTaps - 1) * kWidth * 4);
            Buffer.MemoryCopy(read + (ConvTaps - 1) * (qWidth + kWidth), batchV + (long)rs * 3 * vWidth, (ConvTaps - 1) * vWidth * 4, (ConvTaps - 1) * vWidth * 4);
            rs = rk + 1;
        }
        var projections = new MatMulBatch(dimAct, count);
        projections.Add(w.Q, batchQ + 2 * qWidth, 3 * qWidth);
        projections.Add(w.K, batchK + 2 * kWidth, 3 * kWidth);
        projections.Add(w.V, batchV + 2 * vWidth, 3 * vWidth);
        projections.Add(w.Gate, gateOut, g.OutputWidth);
        clock.PoolRun();
        MatMulBatch.Run(pool, &projections);
        clock.Lap(Stage.AttentionQkvg);

        const int maxPlans = 16;
        var plans = stackalloc AttentionBatch[Math.Min(count, maxPlans)];
        var planCount = 0;
        var tasks = 0;
        var half = g.QkDim / 2;
        for (var rs = 0; rs < count;)
        {
            var slot = rowSlots[rs];
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == slot) rk++;
            ref var view = ref slotViews![slot];
            var live = QkvOf(view.State, l);
            var histBase = view.HistPending ? QkvOf(view.Snapshot, l) : live;
            var liveK = live + (ConvTaps - 1) * qWidth;
            var liveV = liveK + (ConvTaps - 1) * kWidth;
            var histK = histBase + (ConvTaps - 1) * qWidth;
            var histV = histK + (ConvTaps - 1) * kWidth;
            for (var t = rs; t <= rk; t++)
            {
                if (t > rs)
                {
                    ChainTriple(batchQ, t, t - rs, histBase, qWidth);
                    ChainTriple(batchK, t, t - rs, histK, kWidth);
                    ChainTriple(batchV, t, t - rs, histV, vWidth);
                }
                Ops.Taps3(w.QTaps, qWidth, batchQ + ((long)t * 3 + 2) * qWidth, qConv + (long)t * qWidth);
                Ops.Taps3(w.KTaps, kWidth, batchK + ((long)t * 3 + 2) * kWidth, kConv + (long)t * kWidth);
                Ops.Taps3(w.VTaps, vWidth, batchV + ((long)t * 3 + 2) * vWidth, vConv + (long)t * vWidth);
            }
            if (rk > rs)
            {
                Buffer.MemoryCopy(batchQ + (long)(rk - 1) * 3 * qWidth + 2 * qWidth, live, qWidth * 4, qWidth * 4);
                Buffer.MemoryCopy(batchQ + (long)rk * 3 * qWidth + 2 * qWidth, live + qWidth, qWidth * 4, qWidth * 4);
                Buffer.MemoryCopy(batchK + (long)(rk - 1) * 3 * kWidth + 2 * kWidth, liveK, kWidth * 4, kWidth * 4);
                Buffer.MemoryCopy(batchK + (long)rk * 3 * kWidth + 2 * kWidth, liveK + kWidth, kWidth * 4, kWidth * 4);
                Buffer.MemoryCopy(batchV + (long)(rk - 1) * 3 * vWidth + 2 * vWidth, liveV, vWidth * 4, vWidth * 4);
                Buffer.MemoryCopy(batchV + (long)rk * 3 * vWidth + 2 * vWidth, liveV + vWidth, vWidth * 4, vWidth * 4);
            }
            else
            {
                Buffer.MemoryCopy(batchQ + (long)rk * 3 * qWidth + qWidth, live, 2 * qWidth * 4, 2 * qWidth * 4);
                Buffer.MemoryCopy(batchK + (long)rk * 3 * kWidth + kWidth, liveK, 2 * kWidth * 4, 2 * kWidth * 4);
                Buffer.MemoryCopy(batchV + (long)rk * 3 * vWidth + vWidth, liveV, 2 * vWidth * 4, 2 * vWidth * 4);
            }
            var enter = view.Length;
            var layerKeys = view.Keys + (long)l * capacity * kWidth;
            var layerValues = view.Values + (long)l * capacity * vWidth;
            var layerKeyScales = view.KeyScales + (long)l * capacity * g.KvHeads;
            var layerValueScales = view.ValueScales + (long)l * capacity * g.KvHeads;
            for (var t = rs; t <= rk; t++)
            {
                var p = enter + t - rs;
                var q = qConv + (long)t * qWidth;
                var k = kConv + (long)t * kWidth;
                var v = vConv + (long)t * vWidth;
                for (var h = 0; h < g.Heads; h++) Ops.ZeroCenteredRms(q + h * g.QkDim, w.QNorm, g.QkDim, q + h * g.QkDim);
                for (var h = 0; h < g.KvHeads; h++) Ops.ZeroCenteredRms(k + h * g.QkDim, w.KNorm, g.QkDim, k + h * g.QkDim);
                Ops.Rope(q, g.Heads, g.QkDim, ropeCos + p * half, ropeSin + p * half);
                Ops.Rope(k, g.KvHeads, g.QkDim, ropeCos + p * half, ropeSin + p * half);
                for (var h = 0; h < g.Heads; h++)
                    queryScale[t * g.Heads + h] = Quant.QuantizeInt8(q + h * g.QkDim, g.QkDim, queryInt8 + (long)t * qWidth + h * g.QkDim, dimAct.FourBitModel);
                for (var h = 0; h < g.KvHeads; h++)
                {
                    layerKeyScales[(long)p * g.KvHeads + h] = Quant.QuantizeInt8(k + h * g.QkDim, g.QkDim, layerKeys + (long)p * kWidth + h * g.QkDim, dimAct.FourBitModel);
                    layerValueScales[(long)p * g.KvHeads + h] = Quant.QuantizeInt8(v + h * g.VDim, g.VDim, layerValues + (long)p * vWidth + h * g.VDim, dimAct.FourBitModel);
                }
            }
            var attention = new AttentionBatch
            {
                Queries = queryInt8 + (long)rs * qWidth, QueryScales = queryScale + rs * g.Heads,
                Keys = layerKeys, KeyScales = layerKeyScales,
                Values = layerValues, ValueScales = layerValueScales, Output = attnOut + (long)rs * g.OutputWidth,
                Heads = g.Heads, KvHeads = g.KvHeads, QkDim = g.QkDim, VDim = g.VDim, Position = enter,
                Window = g.IsGlobal(l) ? 0 : g.SlidingWindow, Capacity = capacity, CausalRows = true,
            };
            var group = rs * g.KvHeads;
            var partials = attnPartials == null ? null
                : attnPartials + (long)group * AttentionBatch.MaxSplitChunks * Attention.PartialFloats;
            attention.Plan(pool.Threads, rk - rs + 1, partials, attnArrivals + group);
            if (attention.UsesChunks)
                new Span<int>(attnArrivals + group, (rk - rs + 1) * g.KvHeads).Clear();
            plans[planCount++] = attention;
            tasks += attention.TeamTasks;
            rs = rk + 1;
            if (rs < count && planCount < maxPlans) continue;
            clock.Lap(Stage.AttentionPostProjection);
            clock.PoolRun();
            pool.Run(&RunSlotAttention, plans, tasks);
            clock.Lap(Stage.AttentionCore);
            planCount = 0;
            tasks = 0;
        }

        for (var t = 0; t < count; t++)
            Quant.PrepareGateFakeA8(attnOut + (long)t * g.OutputWidth, gateOut + (long)t * g.OutputWidth, g.OutputWidth, model.ProjectionBits, dimAct.Slice(t));
        clock.Lap(Stage.AttentionGate);
        var output = new MatMulBatch(dimAct, count);
        output.Add(w.Out, attnProj, dim);
        clock.PoolRun();
        MatMulBatch.Run(pool, &output);
        clock.Lap(Stage.AttentionOut);
        for (var t = 0; t < count; t++)
            Ops.PostNormAdd(residual + (long)t * dim, attnProj + (long)t * dim, w.PostNorm, w.AttnGate, dim);
        clock.Lap(Stage.AttentionPostNorm);
    }

    void PoolTokensBatch(int row, int* rowSlots, int count, bool initial)
    {
        var head = model.Confidence;
        var probes = head->Probes;
        var inverseRoot = 1f / MathF.Sqrt(dim);
        for (var rs = 0; rs < count;)
        {
            var rk = rs;
            while (rk + 1 < count && rowSlots[rk + 1] == rowSlots[rs]) rk++;
            ref var view = ref slotViews![rowSlots[rs]];
            Buffer.MemoryCopy(view.Cell, cell, dim * 4, dim * 4);
            var liveMax = PoolMaxOf(view.State);
            var liveSum = PoolSumOf(view.State);
            var liveAcc = PoolAccOf(view.State);
            var snapMax = PoolMaxOf(view.Snapshot);
            var snapSum = PoolSumOf(view.Snapshot);
            var snapAcc = PoolAccOf(view.Snapshot);
            var restore = view.PoolPending;
            for (var t = rs; t <= rk; t++)
            {
                var s = stream + (long)t * streamWidth;
                if (initial && t == rs) Buffer.MemoryCopy(s, cell, dim * 4, dim * 4);
                else Ops.Mix4(s, dim, 0.25f, 0.25f, 0.25f, 0.25f, cell);
                for (var p = 0; p < probes; p++)
                {
                    var index = row * probes + p;
                    if (restore && t == rs)
                    {
                        liveMax[index] = snapMax[index];
                        liveSum[index] = snapSum[index];
                        Buffer.MemoryCopy(snapAcc + (long)index * dim, liveAcc + (long)index * dim, dim * 4, dim * 4);
                    }
                    var score = Ops.Dot(cell, head->ProbeVectors + (long)index * dim, dim) * inverseRoot;
                    var acc = liveAcc + (long)index * dim;
                    if (score > liveMax[index])
                    {
                        var rescale = MathF.Exp(liveMax[index] - score);
                        liveSum[index] = liveSum[index] * rescale + 1f;
                        Ops.ScaleAdd(acc, rescale, cell, 1f, dim);
                        liveMax[index] = score;
                    }
                    else
                    {
                        var weight = MathF.Exp(score - liveMax[index]);
                        liveSum[index] += weight;
                        Ops.AddScaled(acc, cell, weight, dim);
                    }
                }
            }
            Buffer.MemoryCopy(cell, view.Cell, dim * 4, dim * 4);
            rs = rk + 1;
        }
    }

    void EngramHashRowsBatch(int* tokens, int* rowSlots, int count, int* rows)
    {
        var heads = g.EngramHeads;
        var runStart = 0;
        for (var t = 0; t < count; t++)
        {
            if (t == 0 || rowSlots[t] != rowSlots[t - 1]) runStart = t;
            ref var view = ref slotViews![rowSlots[t]];
            var prev = PrevOf(view.State);
            var position = view.Length + t - runStart;
            for (var o = 0; o < g.OrderCount; o++)
                for (var h = 0; h < heads; h++)
                {
                    var table = o * heads + h;
                    var order = g.Orders[o];
                    if (position < order - 1) { rows[t * g.EngramTables + table] = -1; continue; }
                    var acc = 0x9E3779B9u * (uint)(table + 1);
                    for (var j = 0; j < order; j++)
                    {
                        int token;
                        var back = t - runStart - j;
                        if (back >= 0) token = tokens[runStart + back];
                        else token = prev[back + 2];
                        acc = (acc ^ (uint)token) * 0x01000193u;
                    }
                    acc ^= acc >> 15;
                    rows[t * g.EngramTables + table] = table * g.EngramSlots + (int)(acc % (uint)g.EngramSlots);
                }
        }
    }

    internal void LogitsForBatchRow(int row, int* rows, int count, float* destination)
    {
        PrepareHead(row);
        var vocab = model.Embedding.Rows;
        var i = 0;
        while (i < count)
        {
            var start = rows[i];
            var end = start + 1;
            i++;
            while (i < count && rows[i] == end) { end++; i++; }
            var alignedStart = start & ~3;
            var alignedEnd = (end + 3) & ~3;
            if (alignedEnd > vocab) alignedEnd = vocab;
            Quant.MatMulRows(model.Embedding, headAct, 1, logits, vocab, alignedStart, alignedEnd);
        }
        for (var k = 0; k < count; k++) destination[k] = logits[rows[k]];
    }

    internal float ConfidenceLogitForSlot(int slot, float* pooledOut, float* scratchRows)
    {
        ref var view = ref slotViews![slot];
        if (view.PoolPending)
        {
            Buffer.MemoryCopy(PoolMaxOf(view.Snapshot), PoolMaxOf(view.State), poolBytes, poolBytes);
            view.PoolPending = false;
        }
        var head = model.Confidence;
        var probes = head->Probes;
        var rows = (g.Layers + 1) * probes;
        var vectors = scratchRows;
        var weights = scratchRows + (long)rows * dim;
        var inverseRoot = 1f / MathF.Sqrt(dim);
        var liveMax = PoolMaxOf(view.State);
        var liveSum = PoolSumOf(view.State);
        var liveAcc = PoolAccOf(view.State);
        for (var i = 0; i < rows; i++)
        {
            var v = vectors + (long)i * dim;
            Ops.ScaleAdd(v, 0f, liveAcc + (long)i * dim, 1f / liveSum[i], dim);
            Ops.RmsUnit(v, dim, v);
            Ops.ScaleAdd(v, head->Gain[i], v, 0f, dim);
        }
        var logit = head->Bias[0];
        for (var q = 0; q < head->Queries; q++)
        {
            for (var i = 0; i < rows; i++)
                weights[i] = Ops.Dot(vectors + (long)i * dim, head->QueryVectors + (long)q * dim, dim) * inverseRoot + head->RowBias[q * rows + i];
            Ops.Softmax(weights, rows);
            var pooled = pooledOut + q * dim;
            Mem.Clear(pooled, (nuint)dim * 4);
            for (var i = 0; i < rows; i++) Ops.AddScaled(pooled, vectors + (long)i * dim, weights[i], dim);
        }
        logit += Ops.Dot(pooledOut, head->Projection, head->Queries * dim);
        return logit;
    }

    internal Pool SharedPool => pool;

    int disposed;

    public void Pause() => pool.Pause();

    public void Resume() => pool.Resume();

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        if (ownsPool) pool.Dispose();
        arena.Free();
        Mem.Free(specSnapshot);
    }
}

public sealed unsafe class Engine : EngineCore<NoClock>
{
    public Engine(Model model, int contextLength = 1024, int chunkSize = 64, int threads = 1)
        : base(model, contextLength, chunkSize, ThreadPolicy.Default.WithThreads(threads), null, default)
    {
    }

    public Engine(Model model, ThreadPolicy policy, int contextLength = 1024, int chunkSize = 64)
        : base(model, contextLength, chunkSize, policy, null, default)
    {
    }

    internal Engine(Model model, int contextLength, int chunkSize, ThreadPolicy policy, Pool? shared, bool speculative = true)
        : base(model, contextLength, chunkSize, policy, shared, default, speculative: speculative)
    {
    }
}
}

namespace Unity.Scripting.LifecycleManagement
{
    [System.AttributeUsage(System.AttributeTargets.Field | System.AttributeTargets.Property)]
    file sealed class NoAutoStaticsCleanupAttribute : System.Attribute
    {
    }
}

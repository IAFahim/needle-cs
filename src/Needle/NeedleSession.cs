using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace Needle;

public sealed class NeedleOptions
{
    public int Threads { get; init; } = 1;
    public ThreadPolicy? Threading { get; init; }
    public FrameBudget FrameBudget { get; init; }
    public int Context { get; init; } = 2048;
    public int ReasoningBudget { get; init; } = 96;
    public int MaxReasoningTokens { get => ReasoningBudget; init => ReasoningBudget = value; }
    public int MaxCallTokens { get; init; } = 384;
    public string? System { get; init; }
    public bool AutoDate { get; init; }
    public float RefuseBelow { get; init; } = 0.1f;
    public int RetrievalTopK { get; init; } = int.MaxValue;
    public bool JumpForward { get; init; }

    public bool PromptLookup { get; init; }

    public bool Stateless { get; init; }

    public bool Repair { get; init; } = true;

    internal ThreadPolicy ResolvedThreading => Threading ?? ThreadPolicy.Default.WithThreads(Threads);

    internal NeedleOptions WithStateless(bool stateless) => new()
    {
        Threads = Threads,
        Threading = Threading,
        FrameBudget = FrameBudget,
        Context = Context,
        ReasoningBudget = ReasoningBudget,
        MaxCallTokens = MaxCallTokens,
        System = System,
        AutoDate = AutoDate,
        RefuseBelow = RefuseBelow,
        RetrievalTopK = RetrievalTopK,
        JumpForward = JumpForward,
        PromptLookup = PromptLookup,
        Stateless = stateless,
        Repair = Repair,
    };
}

public sealed record FunctionCall(string Name, string ArgumentsJson);

public sealed record CallValidation(bool Repaired, bool Negated, bool Invalid, IReadOnlyList<string> Ungrounded)
{
    public static CallValidation Clean { get; } = new(false, false, false, Array.Empty<string>());

    public bool IsClean => !Repaired && !Negated && !Invalid && Ungrounded.Count == 0;
}

public sealed class CallResult
{
    public bool Success { get; init; } = true;
    public string? Error { get; init; }
    public IReadOnlyList<FunctionCall> FunctionCalls { get; init; } = Array.Empty<FunctionCall>();
    public IReadOnlyList<FunctionCall> SuppressedCalls { get; init; } = Array.Empty<FunctionCall>();
    public CallValidation Validation { get; init; } = CallValidation.Clean;
    public string Reasoning { get; init; } = "";
    public string Response { get; init; } = "";
    public float? Confidence { get; init; }
    public float? HeadConfidence { get; init; }
    public float? DecodeConfidence { get; init; }
    public int PrefillTokens { get; init; }
    public int DecodeTokens { get; init; }
    public double TimeToFirstTokenMs { get; init; }
    public double PrefillTps { get; init; }
    public double DecodeTps { get; init; }
    public double TotalMs { get; init; }

    public string ToJson()
    {
        var b = new StringBuilder("{\"success\":");
        b.Append(Success ? "true" : "false").Append(",\"error\":");
        if (Error == null) b.Append("null"); else JsonValue.WriteString(b, Error);
        b.Append(",\"type\":\"").Append(FunctionCalls.Count > 0 ? "call" : "respond").Append("\",\"function_calls\":");
        WriteCalls(b, FunctionCalls);
        b.Append(",\"suppressed_calls\":");
        WriteCalls(b, SuppressedCalls);
        b.Append(",\"validation\":{\"ungrounded\":[");
        for (var i = 0; i < Validation.Ungrounded.Count; i++)
        {
            if (i > 0) b.Append(',');
            JsonValue.WriteString(b, Validation.Ungrounded[i]);
        }
        b.Append("],\"negation\":").Append(Validation.Negated ? "true" : "false").Append(",\"repaired\":").Append(Validation.Repaired ? "true" : "false").Append('}');
        b.Append(",\"reasoning\":");
        JsonValue.WriteString(b, Reasoning);
        b.Append(",\"response\":");
        JsonValue.WriteString(b, Response);
        b.Append(",\"confidence\":").Append(Confidence is { } c ? c.ToString("0.####", CultureInfo.InvariantCulture) : "null");
        b.Append(",\"confidence_head\":").Append(HeadConfidence is { } h ? h.ToString("0.####", CultureInfo.InvariantCulture) : "null");
        b.Append(",\"confidence_decode\":").Append(DecodeConfidence is { } d ? d.ToString("0.####", CultureInfo.InvariantCulture) : "null");
        b.Append(",\"time_to_first_token_ms\":").Append(TimeToFirstTokenMs.ToString("0.##", CultureInfo.InvariantCulture));
        b.Append(",\"prefill_tokens\":").Append(PrefillTokens).Append(",\"prefill_tps\":").Append(PrefillTps.ToString("0.#", CultureInfo.InvariantCulture));
        b.Append(",\"decode_tokens\":").Append(DecodeTokens).Append(",\"decode_tps\":").Append(DecodeTps.ToString("0.#", CultureInfo.InvariantCulture));
        b.Append(",\"total_time_ms\":").Append(TotalMs.ToString("0.##", CultureInfo.InvariantCulture)).Append('}');
        return b.ToString();
    }

    static void WriteCalls(StringBuilder b, IReadOnlyList<FunctionCall> calls)
    {
        b.Append('[');
        for (var i = 0; i < calls.Count; i++)
        {
            if (i > 0) b.Append(',');
            b.Append("{\"name\":");
            JsonValue.WriteString(b, calls[i].Name);
            b.Append(",\"arguments\":").Append(calls[i].ArgumentsJson).Append('}');
        }
        b.Append(']');
    }
}

public static class Extraction
{
    public static string ToolsJson(string schemaJson, string name = "extract", string description = "Extract the fields from the text.")
    {
        var schema = JsonValue.Parse(schemaJson);
        var tool = JsonValue.Object(new[]
        {
            new KeyValuePair<string, JsonValue>("name", JsonValue.Str(schema.GetString("title") ?? name)),
            new KeyValuePair<string, JsonValue>("description", JsonValue.Str(schema.GetString("description") ?? description)),
            new KeyValuePair<string, JsonValue>("parameters", schema),
        });
        return JsonValue.Array(new[] { tool }).ToString();
    }
}

public sealed unsafe partial class NeedleSession : IDisposable
{
    const int ImStart = 4, ImEnd = 5, ThinkStart = 6, ThinkEnd = 7, ToolCallStart = 10, ToolCallEnd = 11, EndOfText = 1;
    const int MaxPieceBytes = 64;
    const int SparseHeadThreshold = 256;
    const int MaxJumpChunk = 512;
    const int MaxDraftTokens = 4;
    const int InputOverheadBytes = 128;
    const int TokenizerInputBytes = 1 << 16;
    const int EmbedderContext = 512;
    const int MinKeyScratchBytes = 64;

    static readonly Regex DateKey = new(@"(?<![A-Za-z])date:");
    static readonly Regex IsoStamp = new(@"\d{4}-\d{2}-\d{2}");

    static ReadOnlySpan<byte> ToolResultHead => "<|im_start|>tool\n<tool_result>"u8;
    static ReadOnlySpan<byte> ToolResultTail => "</tool_result><|im_end|>\n<|im_start|>assistant\n"u8;
    static ReadOnlySpan<byte> FirstQueryHead => "\n"u8;
    static ReadOnlySpan<byte> LaterQueryHead => "<|im_start|>user\n"u8;
    static ReadOnlySpan<byte> QueryTail => "<|im_end|>\n<|im_start|>assistant\n"u8;

    struct TurnProgress
    {
        public long Started, PrefillTicks, FirstTokenTicks;
        public int PromptTokens, DecodeTokens, ReasoningLength, ResponseLength;
        public ReplyFlags Flags;
    }

    readonly Model model;
    readonly NeedleOptions options;
    readonly ToolSet allTools;
    readonly Engine engine;
    readonly Tokenizer tokenizer;
    readonly TokenTrie trie;
    string system;
    string systemText;
    byte[] systemUtf8 = Array.Empty<byte>();
    readonly int maskWords;
    readonly uint* reasoningMask;
    readonly uint* decisionMask;
    readonly uint* responseMask;
    readonly int* sparseRows;
    readonly uint* mask;
    readonly float* scratchLogits;
    readonly float* pooled;
    readonly float* confidenceScratch;
    readonly int embeddingWidth;
    readonly int contextCapacity;
    readonly int embedderCapacity;
    readonly int maxInputBytes;
    readonly byte[] inputBuffer;
    readonly int[] promptIds;
    readonly int[] thinkEndForced;
    readonly int[] callClosing;
    readonly int[] responseClosing;
    readonly byte[] callText;
    readonly byte[] keyScratch;
    readonly CallSpan[] callSpans;
    readonly bool retrieval;
    readonly float[] toolEmbeddings;
    readonly float[] toolScores;
    readonly int[] chosenTools;
    readonly int[] activeTools;
    int activeToolCount = -1;
    int callTextLength;
    int restoredCallCount;
    int cancelRequested;
    NeedleChannel hostChannel;
    ulong hostTicket;
    int disposed;
    Engine? embedder;
    ToolSet active;
    Grammar grammar;
    object? candidateSinks;
    bool turnOne = true;
    readonly int[] specHistory;
    readonly uint* specMasks;
    int specHistoryLength;
    int specPrimedLength;
    int[]? pendingClosing;
    bool pendingClosingCounted;
    readonly byte[] restored;
    int restoredLength;
    readonly RepairPlan? repairPlan;
    readonly Triggers? triggers;
    ulong route;
    readonly RepairScratch? repairScratch;
    readonly RepairText? repairRequest;
    readonly RepairText? repairHistory;
    DateTime? repairToday;
    RepairOutcome lastRepair;

    public NeedleSession(Model model, string toolsJson, NeedleOptions? options = null)
        : this(model, toolsJson, null, default, options)
    {
    }

    public NeedleSession(Model model, string toolsJson, ReadOnlySpan<byte> primedPrefix, NeedleOptions? options = null)
        : this(model, toolsJson, null, primedPrefix, options, hasPrimedPrefix: true)
    {
    }

    internal NeedleSession(Model model, string toolsJson, GrammarProgram* precompiled, ReadOnlySpan<byte> primedPrefix, NeedleOptions? options, bool hasPrimedPrefix = false)
    {
        this.model = model;
        this.options = options ?? new NeedleOptions();
        allTools = new ToolSet(toolsJson);
        engine = new Engine(model, this.options.Context, 64, this.options.ResolvedThreading, null, this.options.PromptLookup) { Pooling = true };
        var vocabulary = model.GetVocabulary();
        tokenizer = new Tokenizer(vocabulary, TokenizerInputBytes);
        trie = new TokenTrie(vocabulary.Trie);
        systemText = this.options.System ?? "";
        systemUtf8 = Encoding.UTF8.GetBytes(systemText);
        system = BuildSystem(systemText, this.options.AutoDate);
        contextCapacity = Math.Min(this.options.Context, model.Geometry.MaxSeq);
        embedderCapacity = Math.Min(EmbedderContext, model.Geometry.MaxSeq);
        maxInputBytes = Math.Max(1, Math.Min(TokenizerInputBytes - InputOverheadBytes, this.options.Context * 16));
        maskWords = trie.Words;
        mask = (uint*)Mem.AllocZeroed((nuint)maskWords * 4);
        scratchLogits = (float*)Mem.Alloc((nuint)model.VocabSize * 4);
        sparseRows = (int*)Mem.Alloc((nuint)SparseHeadThreshold * 4);
        var head = model.Confidence;
        embeddingWidth = head != null ? head->Queries * model.Geometry.Dim : 0;
        pooled = (float*)Mem.AllocZeroed((nuint)Math.Max(1, embeddingWidth) * 4);
        confidenceScratch = head != null ? (float*)Mem.AllocZeroed((nuint)((model.Geometry.Layers + 1) * head->Probes * (model.Geometry.Dim + 1)) * 4) : null;
        reasoningMask = CopySharedMask(vocabulary);
        decisionMask = CopyMask(reasoningMask, ToolCallStart, ImEnd, EndOfText);
        responseMask = CopyMask(reasoningMask, ImEnd, EndOfText);
        responseMask[ThinkEnd / 32] &= ~(1u << (ThinkEnd % 32));
        var newline = Tokens("\n", false);
        thinkEndForced = Concatenate(new[] { ThinkEnd }, newline);
        callClosing = Concatenate(new[] { ToolCallEnd, ImEnd }, newline);
        responseClosing = Concatenate(new[] { ImEnd }, newline);
        inputBuffer = new byte[maxInputBytes + InputOverheadBytes];
        promptIds = new int[3 * (maxInputBytes + InputOverheadBytes) + 16];
        specHistory = this.options.PromptLookup ? new int[contextCapacity] : Array.Empty<int>();
        specMasks = this.options.PromptLookup ? (uint*)Mem.Alloc((nuint)(MaxDraftTokens * maskWords) * 4) : null;
        callText = new byte[Math.Max(1, this.options.MaxCallTokens) * MaxPieceBytes];
        callSpans = new CallSpan[Math.Max(1, this.options.MaxCallTokens)];
        keyScratch = new byte[Math.Max(MinKeyScratchBytes, allTools.Aliases.LongestPropertyAlias + 2)];
        restored = new byte[callText.Length * 2 + 1024];
        if (this.options.Repair)
        {
            repairPlan = new RepairPlan(allTools, toolsJson);
            repairScratch = new RepairScratch(callSpans.Length, Math.Max(64, callSpans.Length * 4), restored.Length + repairPlan.LongestValue * 8);
            repairRequest = new RepairText(maxInputBytes + 16);
            repairHistory = new RepairText(Math.Max(16384, maxInputBytes * 4));
            repairToday = ParseToday(system);
            LoadHistory();
        }
        triggers = Triggers.Compile(allTools, toolsJson, maxInputBytes);
        retrieval = allTools.Tools.Count > this.options.RetrievalTopK && model.Confidence != null;
        toolEmbeddings = retrieval ? new float[allTools.Tools.Count * embeddingWidth] : Array.Empty<float>();
        toolScores = retrieval ? new float[allTools.Tools.Count] : Array.Empty<float>();
        chosenTools = retrieval ? new int[Math.Max(0, this.options.RetrievalTopK)] : Array.Empty<int>();
        activeTools = retrieval ? new int[Math.Max(0, this.options.RetrievalTopK)] : Array.Empty<int>();
        active = allTools;
        try
        {
            grammar = precompiled != null ? new Grammar(precompiled) : new Grammar(active.Tools);
            if (retrieval)
            {
                if (hasPrimedPrefix) throw new ArgumentException("a primed prefix cannot be combined with tool retrieval; raise RetrievalTopK or drop the prefix");
                IndexTools();
            }
            else if (hasPrimedPrefix) ImportPrimedPrefix(primedPrefix);
            else Prime(active);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public int ContextUsed => engine.Length;

    public int MaxInputBytes => maxInputBytes;

    internal int LastCallPasses { get; private set; }

    public ReadOnlySpan<byte> Ungrounded => repairScratch == null || (lastRepair & RepairOutcome.Ungrounded) == 0 ? default : new ReadOnlySpan<byte>(repairScratch.Ungrounded, 0, repairScratch.UngroundedLength);

    static DateTime? ParseToday(string system)
    {
        var match = IsoStamp.Match(system);
        return match.Success && DateTime.TryParseExact(match.Value, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out var day) ? day : null;
    }

    void LoadHistory()
    {
        if (repairHistory == null) return;
        repairHistory.Load(systemUtf8);
        repairRequest!.Clear();
    }

    void TrackInput(ReadOnlySpan<byte> input, bool toolResult)
    {
        route = toolResult || triggers == null || retrieval ? 0 : triggers.Match(input);
        if (repairHistory == null) return;
        if (options.Stateless && !toolResult) LoadHistory();
        if (!toolResult) repairRequest!.Load(input);
        repairHistory.Append(input);
    }

    public void RequestCancel() => System.Threading.Volatile.Write(ref cancelRequested, 1);

    internal void SetHostTicket(in NeedleChannel channel, ulong ticket)
    {
        hostChannel = channel;
        hostTicket = ticket;
    }

    static string BuildSystem(string text, bool autoDate)
    {
        if (!autoDate || DateKey.IsMatch(text) || IsoStamp.IsMatch(text)) return text;
        var fact = DateTime.Now.ToString("'date: 'yyyy-MM-dd ddd HH:mm", CultureInfo.InvariantCulture);
        if (string.IsNullOrWhiteSpace(text)) return fact;
        return text.TrimStart().StartsWith('{') ? text : fact + "; " + text;
    }

    uint* CopyMask(uint* source, params int[] extraTokens)
    {
        var copy = (uint*)Mem.Alloc((nuint)maskWords * 4);
        new ReadOnlySpan<uint>(source, maskWords).CopyTo(new Span<uint>(copy, maskWords));
        foreach (var id in extraTokens) copy[id / 32] |= 1u << (id % 32);
        return copy;
    }

    static int[] Concatenate(int[] head, int[] tail)
    {
        var joined = new int[head.Length + tail.Length];
        head.CopyTo(joined, 0);
        tail.CopyTo(joined, head.Length);
        return joined;
    }

    int[] Tokens(string text, bool leadingSpace)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var ids = new int[bytes.Length * 3 + 8];
        var count = tokenizer.Encode(bytes, ids, leadingSpace);
        return ids[..count];
    }

    void Prime(ToolSet tools)
    {
        var head = (system.Length > 0 ? "<|im_start|>system\n" + system + "<|im_end|>\n" : "") + "<|im_start|>user\n<tools>" + tools.Render() + "</tools>";
        var ids = new List<int> { tokenizer.BeginId };
        ids.AddRange(Tokens(head, true));
        engine.Reset();
        pendingClosing = null;
        engine.Feed(ids.ToArray(), computeLogits: false);
        engine.Mark();
        var primed = Math.Min(ids.Count, specHistory.Length);
        for (var i = 0; i < primed; i++) specHistory[i] = ids[i];
        specPrimedLength = primed;
        specHistoryLength = primed;
        turnOne = true;
    }

    /// <summary>Replaces the system facts and starts a new conversation. The tools and the model stay as they are.</summary>
    public void SetSystem(string? text)
    {
        systemText = text ?? "";
        systemUtf8 = Encoding.UTF8.GetBytes(systemText);
        system = BuildSystem(systemText, options.AutoDate);
        if (repairScratch != null) repairToday = ParseToday(system);
        LoadHistory();
        if (retrieval) activeToolCount = -1;
        else Prime(active);
    }

    public void Reset()
    {
        LoadHistory();
        engine.Rewind();
        turnOne = true;
        specHistoryLength = specPrimedLength;
        pendingClosing = null;
    }

    const int PrefixMagic = 0x3150444E;
    const int TwoBitPrefixVersion = 2;
    const int PrefixVersion = 3;
    const int PrefixHeaderInts = 10;
    const int PrefixKeyBytes = PrefixHeaderInts * sizeof(int);
    const int PrefixHeaderBytes = PrefixKeyBytes + 32;

    static uint PrefixHash(string text)
    {
        var hash = 2166136261u;
        foreach (var b in Encoding.UTF8.GetBytes(text)) hash = (hash ^ b) * 16777619u;
        return hash;
    }

    void WritePrefixHeader(Span<byte> destination)
    {
        var ints = MemoryMarshal.Cast<byte, int>(destination[..PrefixKeyBytes]);
        ints[0] = PrefixMagic;
        ints[1] = model.ProjectionBits == 2 ? TwoBitPrefixVersion : PrefixVersion;
        ints[2] = model.Geometry.Dim;
        ints[3] = model.Geometry.Layers;
        ints[4] = model.VocabSize;
        ints[5] = contextCapacity;
        ints[6] = (int)PrefixHash(allTools.Render());
        ints[7] = (int)PrefixHash(system);
        ints[8] = engine.MarkedLength;
        model.ContentFingerprint().CopyTo(destination[PrefixKeyBytes..PrefixHeaderBytes]);
    }

    public byte[] ExportPrimedPrefix()
    {
        if (retrieval) throw new InvalidOperationException("a primed prefix cannot be exported with tool retrieval; raise RetrievalTopK to use the full catalog");
        var bytes = new byte[PrefixHeaderBytes + (int)engine.PrimedPrefixBytes];
        WritePrefixHeader(bytes);
        engine.ExportPrimedPrefix(bytes.AsSpan(PrefixHeaderBytes));
        return bytes;
    }

    void ImportPrimedPrefix(ReadOnlySpan<byte> primedPrefix)
    {
        if (primedPrefix.Length < 2 * sizeof(int)) throw new ArgumentException("primed prefix is truncated");
        var ints = MemoryMarshal.Cast<byte, int>(primedPrefix[..Math.Min(primedPrefix.Length, PrefixKeyBytes)]);
        if (ints[0] != PrefixMagic) throw new ArgumentException("primed prefix format is not recognized");
        if (ints[1] == TwoBitPrefixVersion && model.ProjectionBits != 2)
            throw new ArgumentException($"primed prefix version {TwoBitPrefixVersion} was baked before {model.ProjectionBits}-bit projection matrices ran correctly; rebake the prefix with this version of Needle");
        if (ints[1] != PrefixVersion && ints[1] != TwoBitPrefixVersion) throw new ArgumentException($"unsupported primed prefix version {ints[1]}; rebake the prefix with this version of Needle");
        if (primedPrefix.Length < PrefixHeaderBytes) throw new ArgumentException("primed prefix is truncated");
        if (ints[2] != model.Geometry.Dim || ints[3] != model.Geometry.Layers || ints[4] != model.VocabSize ||
            ints[5] != contextCapacity || ints[6] != (int)PrefixHash(allTools.Render()) || ints[7] != (int)PrefixHash(system) ||
            !primedPrefix[PrefixKeyBytes..PrefixHeaderBytes].SequenceEqual(model.ContentFingerprint()))
            throw new ArgumentException("primed prefix was created for a different model, tool set, system prompt or context");
        engine.ImportPrimedPrefix(primedPrefix[PrefixHeaderBytes..]);
        turnOne = true;
        specPrimedLength = 0;
        specHistoryLength = 0;
    }

    bool warmed;

    public void WarmUp()
    {
        if (warmed) return;
        warmed = true;
        _ = Complete("Warm up the engine with a short greeting.");
        Reset();
    }

    uint* CopySharedMask(Vocabulary vocabulary)
    {
        var copy = (uint*)Mem.Alloc((nuint)maskWords * 4);
        Buffer.MemoryCopy(vocabulary.ReasoningMask, copy, (nuint)maskWords * 4, (nuint)maskWords * 4);
        return copy;
    }

    public Reply Complete(ReadOnlySpan<byte> utf8Query, Span<byte> utf8Calls) =>
        Run(utf8Query, false, utf8Calls, default, default);

    public Reply Complete(ReadOnlySpan<byte> utf8Query, Span<byte> utf8Calls, Span<byte> utf8Reasoning, Span<byte> utf8Response) =>
        Run(utf8Query, false, utf8Calls, utf8Reasoning, utf8Response);

    public Reply CompleteWithToolResult(ReadOnlySpan<byte> utf8Json, Span<byte> utf8Calls) =>
        Run(utf8Json, true, utf8Calls, default, default);

    public Reply CompleteWithToolResult(ReadOnlySpan<byte> utf8Json, Span<byte> utf8Calls, Span<byte> utf8Reasoning, Span<byte> utf8Response) =>
        Run(utf8Json, true, utf8Calls, utf8Reasoning, utf8Response);

    public Reply Complete<TSink, TCommand>(ReadOnlySpan<byte> utf8Query, Span<TCommand> commands, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct =>
        RunTyped(utf8Query, false, commands, default, default, ref sink);

    public Reply Complete<TSink, TCommand>(ReadOnlySpan<byte> utf8Query, Span<TCommand> commands, Span<byte> utf8Reasoning, Span<byte> utf8Response, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct =>
        RunTyped(utf8Query, false, commands, utf8Reasoning, utf8Response, ref sink);

    public Reply CompleteWithToolResult<TSink, TCommand>(ReadOnlySpan<byte> utf8Json, Span<TCommand> commands, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct =>
        RunTyped(utf8Json, true, commands, default, default, ref sink);

    public Reply CompleteWithToolResult<TSink, TCommand>(ReadOnlySpan<byte> utf8Json, Span<TCommand> commands, Span<byte> utf8Reasoning, Span<byte> utf8Response, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct =>
        RunTyped(utf8Json, true, commands, utf8Reasoning, utf8Response, ref sink);

    enum TurnPhase : byte { Idle, Prefill, Reason, Respond, Calls, Done }

    // Everything a turn carries from one step to the next. Ask runs the steps back to back; a streamed turn runs
    // them a slice at a time. Both run the same code in the same order, so their output is the same bit for bit.
    struct TurnCursor
    {
        public TurnPhase Phase;
        public TurnProgress Progress;
        public int PromptFed;
        public int Index;
        public bool FirstPiece;
        public int Next;
        public bool CallsReady;
        public GrammarState Grammar;
        public double LogProbability;
        public int Steps;
        public int Allowed;
        public bool Full;
        public Reply Result;
    }

    TurnCursor turn;

    Reply Run(ReadOnlySpan<byte> input, bool toolResult, Span<byte> calls, Span<byte> reasoning, Span<byte> response)
    {
        if (!BeginTurn(input, toolResult, typed: false)) return turn.Result;
        while (!StepTurn(calls, reasoning, response)) { }
        return turn.Result;
    }

    Reply RunTyped<TSink, TCommand>(ReadOnlySpan<byte> input, bool toolResult, Span<TCommand> commands, Span<byte> reasoning, Span<byte> response, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct
    {
        if (!BeginTurn(input, toolResult, typed: true)) return turn.Result;
        while (turn.Phase != TurnPhase.Calls)
            if (StepTurn(default, reasoning, response)) return turn.Result;
        var reply = GenerateCallsTyped(ref turn.Progress, commands, ref sink);
        End(reply);
        return reply;
    }

    /// <summary>
    /// Starts a turn: checks the input, encodes the prompt and queues it for prefill. False when the turn already
    /// ended (the reply is in <see cref="TurnResult"/>); the model has not run yet either way.
    /// </summary>
    bool BeginTurn(ReadOnlySpan<byte> input, bool toolResult, bool typed)
    {
        turn = default;
        turn.Progress.Started = Stopwatch.GetTimestamp();
        System.Threading.Volatile.Write(ref cancelRequested, 0);
        if (HostCancelled) return !End(Abandon(ReplyStatus.Cancelled, FailureReason.None, turn.Progress));
        if (!toolResult && input.Length == 0) return !End(Failed(FailureReason.EmptyInput, turn.Progress));
        if (input.Length > maxInputBytes) return !End(Failed(FailureReason.InputTooLong, turn.Progress));
        if (retrieval && typed) return !End(Failed(FailureReason.ToolContextFailed, turn.Progress));
        if (retrieval && !toolResult)
        {
            var selection = SelectTools(input);
            if (selection != FailureReason.None) return !End(Failed(selection, turn.Progress));
        }
        if (!ReplayPendingClosing()) return !End(Failed(FailureReason.ContextExhausted, turn.Progress));
        turn.Progress.PromptTokens = EncodePrompt(input, toolResult);
        if (engine.Length + turn.Progress.PromptTokens > contextCapacity) return !End(Failed(FailureReason.ContextExhausted, turn.Progress));
        turnOne = false;
        TrackInput(input, toolResult);
        turn.Phase = TurnPhase.Prefill;
        return true;
    }

    bool End(Reply reply)
    {
        turn.Result = reply;
        turn.Phase = TurnPhase.Done;
        return true;
    }

    /// <summary>
    /// Runs one step of the current turn: one prefill chunk, one reasoning or response token, one call step (a
    /// token, or a jump-forward or speculative chunk) or the closing. True when the turn has ended.
    /// </summary>
    bool StepTurn(Span<byte> calls, Span<byte> reasoning, Span<byte> response)
    {
        if (HostCancelled) return End(Abandon(ReplyStatus.Cancelled, FailureReason.None, turn.Progress));
        switch (turn.Phase)
        {
            case TurnPhase.Prefill:
                PrefillStep();
                return false;
            case TurnPhase.Reason:
                return ReasonStep(reasoning);
            case TurnPhase.Respond:
                return RespondStep(response);
            case TurnPhase.Calls:
                return CallsStep(calls);
            default:
                return true;
        }
    }

    // Engine.Feed walks a prompt in chunks of the engine's chunk size, so feeding it one chunk per step runs
    // exactly the same forward passes as feeding it whole.
    void PrefillStep()
    {
        var total = turn.Progress.PromptTokens;
        var count = Math.Min(engine.ChunkSize, total - turn.PromptFed);
        var last = turn.PromptFed + count == total;
        engine.Feed(new ReadOnlySpan<int>(promptIds, turn.PromptFed, count), computeLogits: last);
        turn.PromptFed += count;
        if (!last) return;
        RecordSpecHistory(new ReadOnlySpan<int>(promptIds, 0, total));
        turn.Progress.PrefillTicks = Stopwatch.GetTimestamp() - turn.Progress.Started;
        turn.Phase = TurnPhase.Reason;
        turn.Index = 0;
        turn.FirstPiece = true;
    }

    bool ReasonStep(Span<byte> reasoning)
    {
        ref var progress = ref turn.Progress;
        var budget = options.FrameBudget;
        if (turn.Index < options.ReasoningBudget)
        {
            if (CancelRequested) return End(Abandon(ReplyStatus.Cancelled, FailureReason.None, progress));
            var next = ArgMax(reasoningMask);
            if (next < 0) return End(Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress));
            if (turn.Index == 0) progress.FirstTokenTicks = Stopwatch.GetTimestamp() - progress.Started;
            if (next != ThinkEnd)
            {
                AppendPiece(next, turn.FirstPiece, reasoning, ref progress.ReasoningLength, ref progress.Flags, ReplyFlags.ReasoningTruncated);
                turn.FirstPiece = false;
                if (!TryFeed(next)) return End(Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress));
                RecordSpecHistory(next);
                progress.DecodeTokens++;
                if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return End(Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress));
                turn.Index++;
                return false;
            }
        }
        if (!thinkEndFolded)
        {
            if (!TryFeed(thinkEndForced)) return End(Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress));
            for (var f = 0; f < thinkEndForced.Length; f++) RecordSpecHistory(thinkEndForced[f]);
        }
        var decision = route != 0 ? ToolCallStart : ArgMax(decisionMask);
        if (decision < 0) return End(Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress));
        if (decision != ToolCallStart)
        {
            turn.Phase = TurnPhase.Respond;
            turn.Next = decision;
            turn.Index = 0;
            return false;
        }
        if (!TryFeed(ToolCallStart)) return End(Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress));
        RecordSpecHistory(ToolCallStart);
        turn.Phase = TurnPhase.Calls;
        turn.CallsReady = false;
        return false;
    }

    bool RespondStep(Span<byte> response)
    {
        ref var progress = ref turn.Progress;
        var budget = options.FrameBudget;
        if (turn.Index < options.MaxCallTokens && turn.Next != ImEnd && turn.Next != EndOfText)
        {
            if (CancelRequested) return End(Abandon(ReplyStatus.Cancelled, FailureReason.None, progress));
            AppendPiece(turn.Next, turn.Index == 0, response, ref progress.ResponseLength, ref progress.Flags, ReplyFlags.ResponseTruncated);
            if (!TryFeed(turn.Next)) return End(Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress));
            progress.DecodeTokens++;
            if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return End(Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress));
            turn.Next = ArgMax(responseMask);
            if (turn.Next < 0) return End(Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress));
            turn.Index++;
            return false;
        }
        if (!FinishClosing(responseClosing, countPass: false)) return End(Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress));
        var confidence = (float)HeadProbability();
        return End(new Reply(ReplyStatus.Responded, FailureReason.None, progress.Flags, confidence, confidence, float.NaN, 0, 0,
            progress.ReasoningLength, progress.ResponseLength, progress.PromptTokens, progress.DecodeTokens, progress.PrefillTicks, progress.FirstTokenTicks, Stopwatch.GetTimestamp() - progress.Started));
    }

    bool CallsStep(Span<byte> calls)
    {
        if (!turn.CallsReady)
        {
            turn.Grammar = Grammar.Start(grammar.Program, route);
            turn.LogProbability = 0.0;
            turn.Steps = 0;
            callTextLength = 0;
            LastCallPasses = 0;
            trie.Allow(grammar.Program, turn.Grammar, mask);
            turn.Allowed = MaskCount(mask, maskWords);
            turn.Full = true;
            turn.CallsReady = true;
        }
        if (!Grammar.Complete(turn.Grammar))
        {
            var interrupted = CallStep(out var complete);
            if (interrupted.HasValue) return End(interrupted.Value);
            if (!complete) return false;
        }
        return End(FinishCalls(calls));
    }

    /// <summary>One pass of the constrained call loop: a token, or a forced or speculative chunk.</summary>
    Reply? CallStep(out bool complete)
    {
        complete = false;
        ref var progress = ref turn.Progress;
        var budget = options.FrameBudget;
        var jump = options.JumpForward;
        var state = turn.Grammar;
        var logProbability = turn.LogProbability;
        var steps = turn.Steps;
        var allowed = turn.Allowed;
        var full = turn.Full;
        var buffer = stackalloc byte[256];
        var chunkIds = stackalloc int[MaxJumpChunk];
        var draftAllowed = stackalloc int[MaxDraftTokens];
        var draftProbs = stackalloc float[MaxDraftTokens];
        if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
        if (steps >= options.MaxCallTokens) return Abandon(ReplyStatus.Failed, FailureReason.CallTokenBudgetExceeded, progress);
        if (allowed == 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
        int pick;
        float probability;
        if (jump && allowed == 1)
        {
            pick = SoleAllowed(mask, maskWords, sparseRows);
            probability = 1f;
        }
        else if (full) pick = ArgMaxWithProbability(mask, out probability);
        else pick = ArgMaxSparse(scratchLogits, sparseRows, allowed, out probability);
        if (pick < 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
        if (steps == 0 && progress.FirstTokenTicks == 0) progress.FirstTokenTicks = Stopwatch.GetTimestamp() - progress.Started;
        var length = tokenizer.ConstraintBytes(pick, buffer);
        if (callTextLength + length > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
        var cursor = &state;
        for (var b = 0; b < length; b++)
        {
            if (!Grammar.Advance(grammar.Program, cursor, buffer[b])) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
            callText[callTextLength++] = buffer[b];
        }
        logProbability += Math.Log(Math.Max(probability, 1e-9));
        steps++;
        progress.DecodeTokens++;
        if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
        RecordSpecHistory(pick);
        chunkIds[0] = pick;
        var chunkCount = 1;
        var maskFresh = false;
        if (jump && !Grammar.Complete(state))
        {
            while (chunkCount < MaxJumpChunk && !Grammar.Complete(state))
            {
                if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
                if (steps >= options.MaxCallTokens) return Abandon(ReplyStatus.Failed, FailureReason.CallTokenBudgetExceeded, progress);
                trie.Allow(grammar.Program, state, mask);
                maskFresh = true;
                allowed = MaskCount(mask, maskWords);
                if (allowed != 1) break;
                var forced = SoleAllowed(mask, maskWords, sparseRows);
                var forcedLength = tokenizer.ConstraintBytes(forced, buffer);
                if (forcedLength <= 0) break;
                if (callTextLength + forcedLength > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
                for (var b = 0; b < forcedLength; b++)
                {
                    if (!Grammar.Advance(grammar.Program, cursor, buffer[b])) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
                    callText[callTextLength++] = buffer[b];
                }
                chunkIds[chunkCount++] = forced;
                steps++;
                progress.DecodeTokens++;
                RecordSpecHistory(forced);
                if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
            }
        }
        if (jump && chunkCount > 1 && CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
        var draftStart = chunkCount;
        var specFed = false;
        if (options.PromptLookup && chunkCount == 1 && !Grammar.Complete(state))
        {
            var scratchState = state;
            var drafts = ProposeDrafts(&scratchState, chunkIds, chunkCount, draftAllowed, steps, buffer);
            if (drafts > 0)
            {
                if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
                engine.CheckpointSpec();
                chunkCount += drafts;
                if (!FeedCallChunk(new ReadOnlySpan<int>(chunkIds, chunkCount), computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
                var accepted = VerifyDrafts(chunkIds, draftStart, drafts, draftAllowed, draftProbs);
                if (accepted < drafts) engine.RestoreSpec();
                for (var j = 0; j < accepted; j++)
                {
                    var draft = chunkIds[draftStart + j];
                    var draftLength = tokenizer.ConstraintBytes(draft, buffer);
                    if (callTextLength + draftLength > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
                    var draftCursor = &state;
                    for (var b = 0; b < draftLength; b++)
                    {
                        if (!Grammar.Advance(grammar.Program, draftCursor, buffer[b])) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
                        callText[callTextLength++] = buffer[b];
                    }
                    RecordSpecHistory(draft);
                    logProbability += Math.Log(Math.Max(draftProbs[j], 1e-9));
                    steps++;
                    progress.DecodeTokens++;
                    if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
                }
                chunkCount = draftStart + accepted;
                specFed = accepted == drafts;
                maskFresh = false;
            }
        }
        var chunk = new ReadOnlySpan<int>(chunkIds, chunkCount);
        if (Grammar.Complete(state))
        {
            if (!specFed && !FeedCallChunk(chunk, computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
            turn.Grammar = state;
            turn.LogProbability = logProbability;
            turn.Steps = steps;
            complete = true;
            return null;
        }
        if (!maskFresh)
        {
            trie.Allow(grammar.Program, state, mask);
            allowed = MaskCount(mask, maskWords);
        }
        if (allowed == 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
        if (allowed <= SparseHeadThreshold)
        {
            ExtractIds(mask, maskWords, sparseRows, SparseHeadThreshold);
            if (!specFed && !FeedCallChunk(chunk, computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
            engine.LogitsForRows(sparseRows, allowed, scratchLogits);
            full = false;
        }
        else
        {
            if (specFed) engine.RefreshLastLogits();
            else if (!FeedCallChunk(chunk, computeLogits: true)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
            full = true;
        }
        turn.Grammar = state;
        turn.LogProbability = logProbability;
        turn.Steps = steps;
        turn.Allowed = allowed;
        turn.Full = full;
        return null;
    }

    Reply FinishCalls(Span<byte> calls)
    {
        ref var progress = ref turn.Progress;
        if (!FinishClosing(callClosing, countPass: true)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);

        var head = HeadProbability();
        var decode = Math.Exp(turn.LogProbability / Math.Max(1, turn.Steps));
        var confidence = (float)Math.Min(head, decode);
        if (!CallRestorer.TryRestore(allTools.Aliases, new ReadOnlySpan<byte>(callText, 0, callTextLength), restored, keyScratch, callSpans, out var required, out restoredCallCount))
            return Failed(FailureReason.MalformedCalls, progress);
        restoredLength = required;
        lastRepair = RepairOutcome.None;
        if (repairPlan != null)
        {
            lastRepair = ArgumentRepair.Apply(repairPlan, repairScratch!, repairRequest!, repairHistory!, repairToday, restored, restoredLength, callSpans, ref restoredCallCount, out var repaired);
            if (repaired <= restored.Length) restoredLength = required = repaired;
            progress.Flags |= ToFlags(lastRepair);
        }
        if (required <= calls.Length) new ReadOnlySpan<byte>(restored, 0, required).CopyTo(calls);
        // 4.x: a call below the floor is withheld unless a trigger routed it; a grounding gate withholds it either way.
        var refused = confidence < options.RefuseBelow && route == 0 || (lastRepair & RepairOutcome.Ungrounded) != 0;
        var declined = restoredCallCount == 0 && required <= calls.Length;
        var status = required > calls.Length ? ReplyStatus.Failed : declined ? ReplyStatus.Declined : refused ? ReplyStatus.Refused : ReplyStatus.Called;
        var failure = required > calls.Length ? FailureReason.CallsBufferTooSmall : FailureReason.None;
        return new Reply(status, failure, progress.Flags, confidence, (float)head, (float)decode, restoredCallCount, required,
            progress.ReasoningLength, 0, progress.PromptTokens, progress.DecodeTokens, progress.PrefillTicks, progress.FirstTokenTicks, Stopwatch.GetTimestamp() - progress.Started);
    }

    bool thinkEndFolded;

    int EncodePrompt(ReadOnlySpan<byte> input, bool toolResult)
    {
        var head = toolResult ? ToolResultHead : turnOne ? FirstQueryHead : LaterQueryHead;
        var tail = toolResult ? ToolResultTail : QueryTail;
        var text = new Span<byte>(inputBuffer);
        head.CopyTo(text);
        input.CopyTo(text[head.Length..]);
        tail.CopyTo(text[(head.Length + input.Length)..]);
        var count = tokenizer.Encode(text[..(head.Length + input.Length + tail.Length)], promptIds, false);
        promptIds[count] = ThinkStart;
        var total = count + 1;
        thinkEndFolded = options.ReasoningBudget <= 0 && total + thinkEndForced.Length <= promptIds.Length;
        if (thinkEndFolded)
        {
            thinkEndForced.CopyTo(promptIds, total);
            total += thinkEndForced.Length;
        }
        return total;
    }

    internal static ReplyFlags ToFlags(RepairOutcome outcome)
    {
        var flags = ReplyFlags.None;
        if ((outcome & (RepairOutcome.Repaired | RepairOutcome.Duplicate)) != 0) flags |= ReplyFlags.Repaired;
        if ((outcome & RepairOutcome.Negated) != 0) flags |= ReplyFlags.Negated;
        if ((outcome & RepairOutcome.Invalid) != 0) flags |= ReplyFlags.Invalid;
        if ((outcome & RepairOutcome.Ungrounded) != 0) flags |= ReplyFlags.Ungrounded;
        return flags;
    }

    GrammarCandidateSinks<TSink>? CandidateSinks<TSink>() where TSink : struct, Tools.IGrammarSink
    {
        var paths = grammar.Program->MaxPaths;
        if (paths <= 1) return null;
        if (candidateSinks is GrammarCandidateSinks<TSink> cached && cached.Current.Length >= paths) return cached;
        var created = new GrammarCandidateSinks<TSink>(paths);
        candidateSinks = created;
        return created;
    }

    Reply GenerateCallsTyped<TSink, TCommand>(ref TurnProgress progress, Span<TCommand> commands, ref TSink sink)
        where TSink : struct, Tools.ICallSink<TCommand>
        where TCommand : struct
    {
        var startCount = sink.CallCount;
        sink.TryTakeCall(out _);
        // The neutral per-call form: with repair on, the constrained bytes are kept as on the JSON path, and a
        // copy of the sink from before the turn lets a repaired call list be replayed into it.
        var record = repairPlan != null;
        var before = record ? sink : default;
        callTextLength = 0;
        var jump = options.JumpForward;
        var budget = options.FrameBudget;
        var state = Grammar.Start(grammar.Program, route);
        var candidates = CandidateSinks<TSink>();
        var logProbability = 0.0;
        var steps = 0;
        var buffer = stackalloc byte[256];
        var chunkIds = stackalloc int[MaxJumpChunk];
        var draftAllowed = stackalloc int[MaxDraftTokens];
        var draftProbs = stackalloc float[MaxDraftTokens];
        var stored = 0;
        LastCallPasses = 0;
        trie.Allow(grammar.Program, state, mask);
        var allowed = MaskCount(mask, maskWords);
        var full = true;
        while (!Grammar.Complete(state))
        {
            if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
            if (steps >= options.MaxCallTokens) return Abandon(ReplyStatus.Failed, FailureReason.CallTokenBudgetExceeded, progress);
            if (allowed == 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
            int pick;
            float probability;
            if (jump && allowed == 1)
            {
                pick = SoleAllowed(mask, maskWords, sparseRows);
                probability = 1f;
            }
            else if (full) pick = ArgMaxWithProbability(mask, out probability);
            else pick = ArgMaxSparse(scratchLogits, sparseRows, allowed, out probability);
            if (pick < 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
            if (steps == 0 && progress.FirstTokenTicks == 0) progress.FirstTokenTicks = Stopwatch.GetTimestamp() - progress.Started;
            var length = tokenizer.ConstraintBytes(pick, buffer);
            if (record && callTextLength + length > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
            var cursor = &state;
            for (var b = 0; b < length; b++)
            {
                if (!Grammar.Advance(grammar.Program, cursor, buffer[b], ref sink, candidates)) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
                if (record) callText[callTextLength++] = buffer[b];
                if (sink.TryTakeCall(out var call) && stored < commands.Length) commands[stored++] = call;
            }
            logProbability += Math.Log(Math.Max(probability, 1e-9));
            steps++;
            progress.DecodeTokens++;
            RecordSpecHistory(pick);
            if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
            chunkIds[0] = pick;
            var chunkCount = 1;
            var maskFresh = false;
            if (jump && !Grammar.Complete(state))
            {
                while (chunkCount < MaxJumpChunk && !Grammar.Complete(state))
                {
                    if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
                    if (steps >= options.MaxCallTokens) return Abandon(ReplyStatus.Failed, FailureReason.CallTokenBudgetExceeded, progress);
                    trie.Allow(grammar.Program, state, mask);
                    maskFresh = true;
                    allowed = MaskCount(mask, maskWords);
                    if (allowed != 1) break;
                    var forced = SoleAllowed(mask, maskWords, sparseRows);
                    var forcedLength = tokenizer.ConstraintBytes(forced, buffer);
                    if (forcedLength <= 0) break;
                    if (record && callTextLength + forcedLength > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
                    for (var b = 0; b < forcedLength; b++)
                    {
                        if (!Grammar.Advance(grammar.Program, cursor, buffer[b], ref sink, candidates)) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
                        if (record) callText[callTextLength++] = buffer[b];
                        if (sink.TryTakeCall(out var forcedCall) && stored < commands.Length) commands[stored++] = forcedCall;
                    }
                    chunkIds[chunkCount++] = forced;
                    steps++;
                    progress.DecodeTokens++;
                    RecordSpecHistory(forced);
                    if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
                }
            }
            if (jump && chunkCount > 1 && CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
            var draftStart = chunkCount;
            var specFed = false;
            if (options.PromptLookup && chunkCount == 1 && !Grammar.Complete(state))
            {
                var scratchState = state;
                var drafts = ProposeDrafts(&scratchState, chunkIds, chunkCount, draftAllowed, steps, buffer);
                if (drafts > 0)
                {
                    if (CancelRequested) return Abandon(ReplyStatus.Cancelled, FailureReason.None, progress);
                    engine.CheckpointSpec();
                    chunkCount += drafts;
                    if (!FeedCallChunk(new ReadOnlySpan<int>(chunkIds, chunkCount), computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
                    var accepted = VerifyDrafts(chunkIds, draftStart, drafts, draftAllowed, draftProbs);
                    if (accepted < drafts) engine.RestoreSpec();
                    for (var j = 0; j < accepted; j++)
                    {
                        var draft = chunkIds[draftStart + j];
                        var draftLength = tokenizer.ConstraintBytes(draft, buffer);
                        if (record && callTextLength + draftLength > callText.Length) return Abandon(ReplyStatus.Failed, FailureReason.CallTextTooLong, progress);
                        var draftCursor = &state;
                        for (var b = 0; b < draftLength; b++)
                        {
                            if (!Grammar.Advance(grammar.Program, draftCursor, buffer[b], ref sink, candidates)) return Abandon(ReplyStatus.Failed, FailureReason.GrammarRejectedToken, progress);
                            if (record) callText[callTextLength++] = buffer[b];
                            if (sink.TryTakeCall(out var draftCall) && stored < commands.Length) commands[stored++] = draftCall;
                        }
                        RecordSpecHistory(draft);
                        logProbability += Math.Log(Math.Max(draftProbs[j], 1e-9));
                        steps++;
                        progress.DecodeTokens++;
                        if (!budget.IsUnlimited && FrameBudgetHit(progress, budget)) return Abandon(ReplyStatus.Failed, FailureReason.FrameBudgetExceeded, progress);
                    }
                    chunkCount = draftStart + accepted;
                    specFed = accepted == drafts;
                    maskFresh = false;
                }
            }
            var chunk = new ReadOnlySpan<int>(chunkIds, chunkCount);
            if (Grammar.Complete(state))
            {
                if (!specFed && !FeedCallChunk(chunk, computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
                break;
            }
            if (!maskFresh)
            {
                trie.Allow(grammar.Program, state, mask);
                allowed = MaskCount(mask, maskWords);
            }
            if (allowed == 0) return Abandon(ReplyStatus.Failed, FailureReason.GrammarDeadEnd, progress);
            if (allowed <= SparseHeadThreshold)
            {
                ExtractIds(mask, maskWords, sparseRows, SparseHeadThreshold);
                if (!specFed && !FeedCallChunk(chunk, computeLogits: false)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
                engine.LogitsForRows(sparseRows, allowed, scratchLogits);
                full = false;
            }
            else
            {
                if (specFed) engine.RefreshLastLogits();
                else if (!FeedCallChunk(chunk, computeLogits: true)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);
                full = true;
            }
        }
        if (!FinishClosing(callClosing, countPass: true)) return Abandon(ReplyStatus.Failed, FailureReason.ContextExhausted, progress);

        var head = HeadProbability();
        var decode = Math.Exp(logProbability / Math.Max(1, steps));
        var confidence = (float)Math.Min(head, decode);
        lastRepair = RepairOutcome.None;
        if (record)
        {
            lastRepair = CallReplay.Repair(grammar.Program, allTools.Aliases, repairPlan!, repairScratch!, repairRequest!, repairHistory!, repairToday,
                new ReadOnlySpan<byte>(callText, 0, callTextLength), restored, keyScratch, callSpans, in before, ref sink, commands, ref stored,
                out restoredCallCount, out restoredLength, out var repairFailure, candidates);
            progress.Flags |= ToFlags(lastRepair);
            if (repairFailure != FailureReason.None) return Failed(repairFailure, progress);
        }
        var total = sink.CallCount - startCount;
        restoredCallCount = total;
        if (total > stored)
            return new Reply(ReplyStatus.Failed, FailureReason.CallsBufferTooSmall, progress.Flags, confidence, (float)head, (float)decode, total, 0,
                progress.ReasoningLength, 0, progress.PromptTokens, progress.DecodeTokens, progress.PrefillTicks, progress.FirstTokenTicks, Stopwatch.GetTimestamp() - progress.Started);
        var status = CallReplay.Status(stored, confidence, options.RefuseBelow, route, lastRepair);
        return new Reply(status, FailureReason.None, progress.Flags, confidence, (float)head, (float)decode, stored, 0,
            progress.ReasoningLength, 0, progress.PromptTokens, progress.DecodeTokens, progress.PrefillTicks, progress.FirstTokenTicks, Stopwatch.GetTimestamp() - progress.Started);
    }

    bool HostCancelled => hostChannel.block != null && hostChannel.IsCancelled(hostTicket);

    bool CancelRequested => System.Threading.Volatile.Read(ref cancelRequested) != 0 || HostCancelled;

    static bool FrameBudgetHit(in TurnProgress progress, in FrameBudget budget)
    {
        if (budget.MaxTokensPerSlice > 0 && progress.DecodeTokens >= budget.MaxTokensPerSlice) return true;
        if (budget.MaxMillisecondsPerSlice <= 0) return false;
        return (Stopwatch.GetTimestamp() - progress.Started) * 1000.0 / Stopwatch.Frequency >= budget.MaxMillisecondsPerSlice;
    }

    double HeadProbability() =>
        confidenceScratch == null ? 1.0 : 1.0 / (1.0 + Math.Exp(-engine.ConfidenceLogit(pooled, confidenceScratch)));

    Reply Failed(FailureReason reason, in TurnProgress progress) =>
        new(ReplyStatus.Failed, reason, progress.Flags, float.NaN, float.NaN, float.NaN, 0, 0,
            progress.ReasoningLength, progress.ResponseLength, progress.PromptTokens, progress.DecodeTokens, progress.PrefillTicks, progress.FirstTokenTicks, Stopwatch.GetTimestamp() - progress.Started);

    Reply Abandon(ReplyStatus status, FailureReason reason, in TurnProgress progress)
    {
        Reset();
        var reply = Failed(reason, progress);
        return status == ReplyStatus.Cancelled ? reply with { Status = ReplyStatus.Cancelled } : reply;
    }

    bool TryFeed(ReadOnlySpan<int> tokens, bool computeLogits = true)
    {
        if (engine.Length + tokens.Length > contextCapacity) return false;
        engine.Feed(tokens, computeLogits);
        return true;
    }

    bool FinishClosing(int[] closing, bool countPass)
    {
        if (options.Stateless)
        {
            if (engine.Length + closing.Length > contextCapacity) return false;
            pendingClosing = closing;
            pendingClosingCounted = countPass;
            return true;
        }
        if (countPass)
        {
            if (!FeedCallChunk(closing, computeLogits: false)) return false;
        }
        else if (!TryFeed(closing, computeLogits: false)) return false;
        if (countPass) for (var c = 0; c < closing.Length; c++) RecordSpecHistory(closing[c]);
        return true;
    }

    bool ReplayPendingClosing()
    {
        var pending = pendingClosing;
        if (pending == null) return true;
        if (!TryFeed(pending, computeLogits: false)) return false;
        if (pendingClosingCounted) for (var c = 0; c < pending.Length; c++) RecordSpecHistory(pending[c]);
        pendingClosing = null;
        return true;
    }

    bool FeedCallChunk(ReadOnlySpan<int> tokens, bool computeLogits)
    {
        if (engine.Length + tokens.Length > contextCapacity) return false;
        engine.Feed(tokens, computeLogits);
        LastCallPasses++;
        return true;
    }

    bool TryFeed(int token, bool computeLogits = true)
    {
        var one = stackalloc int[1];
        one[0] = token;
        return TryFeed(new ReadOnlySpan<int>(one, 1), computeLogits);
    }

    void AppendPiece(int token, bool first, Span<byte> destination, ref int length, ref ReplyFlags flags, ReplyFlags truncated)
    {
        if (destination.IsEmpty) return;
        Span<byte> piece = stackalloc byte[MaxPieceBytes];
        var count = tokenizer.Append(token, piece, first);
        var room = destination.Length - length;
        if (count > room) flags |= truncated;
        var written = Math.Min(count, room);
        piece[..written].CopyTo(destination[length..]);
        length += written;
    }

    int ArgMax(uint* allowed)
    {
        fixed (float* logits = engine.Logits)
            return Ops.ArgMaxMasked(logits, allowed, maskWords, model.VocabSize);
    }

    static int MaskCount(uint* mask, int words)
    {
        int total0 = 0, total1 = 0;
        var w = 0;
        var pairs = words >> 1;
        var q = (ulong*)mask;
        for (; w + 1 < pairs; w += 2)
        {
            total0 += Bits.PopCount(q[w]);
            total1 += Bits.PopCount(q[w + 1]);
        }
        for (; w < pairs; w++) total0 += Bits.PopCount(q[w]);
        for (w *= 2; w < words; w++) total0 += Bits.PopCount(mask[w]);
        return total0 + total1;
    }

    static int ExtractIds(uint* mask, int words, int* rows, int limit)
    {
        var count = 0;
        for (var w = 0; w < words && count < limit; w++)
        {
            var bits = mask[w];
            while (bits != 0 && count < limit)
            {
                rows[count++] = w * 32 + Bits.TrailingZeros(bits);
                bits &= bits - 1;
            }
        }
        return count;
    }

    static int SoleAllowed(uint* mask, int words, int* scratch)
    {
        ExtractIds(mask, words, scratch, 2);
        return scratch[0];
    }

    static int ArgMaxSparse(float* values, int* rows, int count, out float probability)
    {
        var best = -1;
        var peak = float.NegativeInfinity;
        for (var i = 0; i < count; i++)
        {
            var value = values[i];
            if (value > peak) { peak = value; best = rows[i]; }
        }
        probability = best < 0 ? 0f : Ops.BestProbability(values, count, peak);
        return best;
    }

    int ArgMaxWithProbability(uint* allowed, out float probability)
    {
        fixed (float* logits = engine.Logits)
            return Ops.ArgMaxMaskedWithProbability(logits, allowed, maskWords, model.VocabSize, scratchLogits, out probability);
    }

    void RecordSpecHistory(int id)
    {
        if (specHistoryLength < specHistory.Length) specHistory[specHistoryLength++] = id;
    }

    void RecordSpecHistory(ReadOnlySpan<int> ids)
    {
        var room = specHistory.Length - specHistoryLength;
        var count = Math.Min(room, ids.Length);
        for (var i = 0; i < count; i++) specHistory[specHistoryLength++] = ids[i];
    }

    int LookupDraft(int* suffix, int n)
    {
        if (n <= 0) return -1;
        for (var p = specHistoryLength - n - 1; p >= 0; p--)
        {
            var match = true;
            for (var i = 0; i < n; i++)
                if (specHistory[p + i] != suffix[i]) { match = false; break; }
            if (match) return specHistory[p + n];
        }
        return -1;
    }

    int ProposeDrafts(GrammarState* scratch, int* chunkIds, int chunkCount, int* draftAllowed, int steps, byte* bytes)
    {
        var suffix = stackalloc int[3];
        var suffixCount = 0;
        for (var i = Math.Max(0, specHistoryLength - 3); i < specHistoryLength; i++) suffix[suffixCount++] = specHistory[i];
        var drafts = 0;
        while (drafts < MaxDraftTokens && steps + drafts + 1 <= options.MaxCallTokens &&
            engine.Length + chunkCount + drafts + 1 <= contextCapacity)
        {
            trie.Allow(grammar.Program, *scratch, mask);
            var allowed = MaskCount(mask, maskWords);
            if (allowed == 0) break;
            var draft = -1;
            for (var n = Math.Min(3, suffixCount); n >= 1; n--)
            {
                var candidate = LookupDraft(suffix + suffixCount - n, n);
                if (candidate < 0) continue;
                var word = candidate / 32;
                if (word < maskWords && (mask[word] & (1u << (candidate % 32))) != 0) { draft = candidate; break; }
            }
            if (draft < 0) break;
            var length = tokenizer.ConstraintBytes(draft, bytes);
            if (length <= 0) break;
            var cursor = scratch;
            var ok = true;
            for (var b = 0; b < length; b++)
                if (!Grammar.Advance(grammar.Program, cursor, bytes[b])) { ok = false; break; }
            if (!ok) break;
            var slot = specMasks + (long)drafts * maskWords;
            for (var w = 0; w < maskWords; w++) slot[w] = mask[w];
            draftAllowed[drafts] = allowed;
            chunkIds[chunkCount + drafts] = draft;
            drafts++;
            if (suffixCount < 3) suffix[suffixCount++] = draft;
            else { suffix[0] = suffix[1]; suffix[1] = suffix[2]; suffix[2] = draft; }
        }
        return drafts;
    }

    int VerifyDrafts(int* chunkIds, int draftStart, int draftCount, int* draftAllowed, float* probs)
    {
        for (var j = 0; j < draftCount; j++)
        {
            var draft = chunkIds[draftStart + j];
            var row = draftStart + j - 1;
            var slot = specMasks + (long)j * maskWords;
            var allowed = draftAllowed[j];
            int pick;
            float probability;
            if (allowed <= SparseHeadThreshold)
            {
                ExtractIds(slot, maskWords, sparseRows, SparseHeadThreshold);
                engine.LogitsForRowsAt(row, sparseRows, allowed, scratchLogits);
                pick = ArgMaxSparse(scratchLogits, sparseRows, allowed, out probability);
            }
            else
            {
                engine.ComputeLogitsAt(row);
                pick = ArgMaxMaskedWithProbability(slot, out probability);
            }
            if (pick != draft) return j;
            probs[j] = probability;
        }
        return draftCount;
    }

    int ArgMaxMaskedWithProbability(uint* allowed, out float probability) =>
        ArgMaxWithProbability(allowed, out probability);

    public float[] Embed(string text)
    {
        EnsureEmbedder();
        var ids = new int[Encoding.UTF8.GetByteCount(text) * 3 + 9];
        ids[0] = tokenizer.BeginId;
        var count = 1 + tokenizer.Encode(Encoding.UTF8.GetBytes(text), ids.AsSpan(1), true);
        if (EmbedTokens(new ReadOnlySpan<int>(ids, 0, count)) != FailureReason.None) throw new InvalidOperationException("context capacity exceeded");
        var result = new float[embeddingWidth];
        new ReadOnlySpan<float>(pooled, embeddingWidth).CopyTo(result);
        return result;
    }

    void EnsureEmbedder()
    {
        if (model.Confidence == null) throw new InvalidOperationException("the model has no confidence head");
        embedder ??= new Engine(model, EmbedderContext, 64, options.ResolvedThreading, engine.SharedPool, false) { Pooling = true };
    }

    FailureReason EmbedTokens(ReadOnlySpan<int> ids)
    {
        if (ids.Length > embedderCapacity) return FailureReason.ContextExhausted;
        embedder!.Reset();
        embedder.Feed(ids, computeLogits: false);
        embedder.ConfidenceLogit(pooled, confidenceScratch);
        var norm = MathF.Sqrt(Ops.SumOfSquares(pooled, embeddingWidth)) + 1e-12f;
        for (var i = 0; i < embeddingWidth; i++) pooled[i] /= norm;
        return FailureReason.None;
    }

    FailureReason EmbedQuery(ReadOnlySpan<byte> query)
    {
        promptIds[0] = tokenizer.BeginId;
        var count = 1 + tokenizer.Encode(query, new Span<int>(promptIds, 1, promptIds.Length - 1), true);
        return EmbedTokens(new ReadOnlySpan<int>(promptIds, 0, count));
    }

    void IndexTools()
    {
        EnsureEmbedder();
        for (var t = 0; t < allTools.Tools.Count; t++)
        {
            var text = Encoding.UTF8.GetBytes(allTools.Tools[t].ToString());
            var ids = new int[text.Length * 3 + 9];
            ids[0] = tokenizer.BeginId;
            var count = 1 + tokenizer.Encode(text, ids.AsSpan(1), true);
            EmbedTokens(new ReadOnlySpan<int>(ids, 0, Math.Min(count, embedderCapacity)));
            new ReadOnlySpan<float>(pooled, embeddingWidth).CopyTo(new Span<float>(toolEmbeddings, t * embeddingWidth, embeddingWidth));
        }
    }

    FailureReason SelectTools(ReadOnlySpan<byte> query)
    {
        var embedded = EmbedQuery(query);
        if (embedded != FailureReason.None) return embedded;
        var toolCount = allTools.Tools.Count;
        for (var t = 0; t < toolCount; t++)
        {
            var dot = 0f;
            var row = t * embeddingWidth;
            for (var j = 0; j < embeddingWidth; j++) dot += pooled[j] * toolEmbeddings[row + j];
            toolScores[t] = dot;
        }
        for (var k = 0; k < chosenTools.Length; k++)
        {
            var best = -1;
            for (var t = 0; t < toolCount; t++)
                if (!IsChosen(t, k) && (best < 0 || toolScores[t] > toolScores[best])) best = t;
            chosenTools[k] = best;
        }
        Array.Sort(chosenTools);
        if (activeToolCount == chosenTools.Length && chosenTools.AsSpan().SequenceEqual(activeTools)) return FailureReason.None;
        return RestrictTools();
    }

    bool IsChosen(int tool, int chosenCount)
    {
        for (var k = 0; k < chosenCount; k++) if (chosenTools[k] == tool) return true;
        return false;
    }

    FailureReason RestrictTools()
    {
        try
        {
            activeToolCount = -1;
            var subset = allTools.Subset(chosenTools);
            var rebuilt = new Grammar(subset.Tools);
            grammar.Dispose();
            grammar = rebuilt;
            active = subset;
            Prime(active);
            chosenTools.CopyTo(activeTools, 0);
            activeToolCount = chosenTools.Length;
            return FailureReason.None;
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException or ArgumentException)
        {
            return FailureReason.ToolContextFailed;
        }
    }

    public void Pause() => engine.Pause();

    public void Resume() => engine.Resume();

    public void Dispose()
    {
        if (System.Threading.Interlocked.Exchange(ref disposed, 1) != 0) return;
        engine.Dispose();
        embedder?.Dispose();
        tokenizer.Dispose();
        trie.Dispose();
        grammar?.Dispose();
        Mem.Free(mask);
        Mem.Free(reasoningMask);
        Mem.Free(decisionMask);
        Mem.Free(responseMask);
        Mem.Free(scratchLogits);
        Mem.Free(sparseRows);
        Mem.Free(specMasks);
        Mem.Free(pooled);
        if (confidenceScratch != null) Mem.Free(confidenceScratch);
    }
}

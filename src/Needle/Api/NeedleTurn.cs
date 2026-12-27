using System;
using System.Buffers.Text;
using System.Diagnostics;
using System.Text;
using System.Threading;

namespace Needle;

public enum TurnEventKind : byte
{
    Thinking,
    Speaking,
    CallStarted,
    ArgumentProgress,
    CallClosed,
    Done,
    Refused,
    Failed,
    Cancelled,
}

internal struct TurnRecord
{
    public const byte Withheld = 1, Ungrounded = 2, Truncated = 4;

    public TurnEventKind Kind;
    public byte Flags;
    public int Call;
    public int Tool;
    public int Start;
    public int Length;
}

internal sealed class TurnLog
{
    readonly TurnRecord[] records;
    readonly byte[] provisional;
    int count;
    int published;
    int provisionalLength;
    int reasoningSeen;
    int responseSeen;
    int progressCall;
    int progressLength;
    CallScanner scanner;

    public TurnLog(NeedleSession session, int reasoningTokens, int callTokens)
    {
        records = new TurnRecord[Math.Max(0, reasoningTokens) + 4 * Math.Max(1, callTokens) + 16];
        provisional = new byte[session.CallBufferBytes * 2 + 4096];
        session.EnsureStreamBuffers();
        Reset();
    }

    public TurnRecord[] Records => records;

    public byte[] Provisional => provisional;

    public int Published => Volatile.Read(ref published);

    public int Count => count;

    public int Polled;

    public void Reset()
    {
        count = 0;
        Volatile.Write(ref published, 0);
        provisionalLength = 0;
        reasoningSeen = 0;
        responseSeen = 0;
        progressCall = -1;
        progressLength = 0;
        scanner = CallScanner.Create();
        Polled = 0;
    }

    public void Publish() => Volatile.Write(ref published, count);

    public void Observe(AgentState state, bool final = false)
    {
        var session = state.Session;
        var reasoning = final ? session.TurnReasoningLength : WholeCharacters(state.Reasoning, session.TurnReasoningLength);
        if (reasoning > reasoningSeen)
        {
            Grow(TurnEventKind.Thinking, reasoningSeen, reasoning - reasoningSeen);
            reasoningSeen = reasoning;
        }
        var response = final ? session.TurnResponseLength : WholeCharacters(state.Response, session.TurnResponseLength);
        if (response > responseSeen)
        {
            Grow(TurnEventKind.Speaking, responseSeen, response - responseSeen);
            responseSeen = response;
        }
        var text = session.TurnCallText;
        if (text.Length <= scanner.Position) return;
        for (;;)
        {
            var scan = scanner.Next(text, out var at);
            if (scan == CallScan.Named)
            {
                var tool = session.TryFindToolAlias(text.Slice(scanner.NameStart, scanner.NameEnd - scanner.NameStart), out var found) ? found : -1;
                Add(new TurnRecord { Kind = TurnEventKind.CallStarted, Call = scanner.Call, Tool = tool });
                continue;
            }
            Progress(text);
            if (scan == CallScan.None) return;
            Closed(session, at);
        }
    }

    internal static int WholeCharacters(ReadOnlySpan<byte> text, int length)
    {
        length = Math.Min(length, text.Length);
        var i = length - 1;
        while (i >= 0 && length - i < 4 && (text[i] & 0xC0) == 0x80) i--;
        if (i < 0) return length;
        var lead = text[i];
        var need = lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;
        return length - i < need ? i : length;
    }

    void Progress(ReadOnlySpan<byte> text)
    {
        var length = scanner.ArgumentsLength(text);
        if (length == 0 || (scanner.Call == progressCall && length == progressLength)) return;
        var tool = CurrentTool();
        if (count > published && records[count - 1].Kind == TurnEventKind.ArgumentProgress && records[count - 1].Call == scanner.Call)
            records[count - 1].Length = length;
        else Add(new TurnRecord { Kind = TurnEventKind.ArgumentProgress, Call = scanner.Call, Tool = tool, Start = scanner.ArgumentsStart, Length = length });
        progressCall = scanner.Call;
        progressLength = length;
    }

    int CurrentTool()
    {
        for (var i = count - 1; i >= 0; i--)
            if (records[i].Kind == TurnEventKind.CallStarted && records[i].Call == scanner.Call) return records[i].Tool;
        return -1;
    }

    void Closed(NeedleSession session, int closeEnd)
    {
        var record = new TurnRecord { Kind = TurnEventKind.CallClosed, Call = scanner.Call, Tool = CurrentTool() };
        if (session.TryProvisionalCall(closeEnd, out var tool, out var arguments, out var withheld, out var ungrounded))
        {
            record.Tool = tool;
            if (withheld) record.Flags |= TurnRecord.Withheld;
            if (ungrounded) record.Flags |= TurnRecord.Ungrounded;
            if (provisionalLength + arguments.Length <= provisional.Length)
            {
                arguments.CopyTo(provisional.AsSpan(provisionalLength));
                record.Start = provisionalLength;
                record.Length = arguments.Length;
                provisionalLength += arguments.Length;
            }
            else record.Flags |= TurnRecord.Truncated;
        }
        else record.Flags |= TurnRecord.Truncated;
        Add(record);
    }

    void Grow(TurnEventKind kind, int start, int length)
    {
        if (count > published && records[count - 1].Kind == kind)
        {
            records[count - 1].Length += length;
            return;
        }
        Add(new TurnRecord { Kind = kind, Call = -1, Tool = -1, Start = start, Length = length });
    }

    void Add(in TurnRecord record)
    {
        if (count >= records.Length - 1) return;
        records[count++] = record;
    }

    public void Finish(AnswerKind kind)
    {
        var end = kind switch
        {
            AnswerKind.Calls or AnswerKind.Text or AnswerKind.Declined => TurnEventKind.Done,
            AnswerKind.Refused => TurnEventKind.Refused,
            AnswerKind.Cancelled => TurnEventKind.Cancelled,
            _ => TurnEventKind.Failed,
        };
        if (count < records.Length) records[count++] = new TurnRecord { Kind = end, Call = -1, Tool = -1 };
        Publish();
    }
}

internal sealed partial class AgentState
{
    public TurnLog? Log;

    public bool Streaming;

    public TurnLog OpenLog() => Log ??= new TurnLog(Session, Session.ReasoningBufferBytes / 64, Session.ResponseBufferBytes / 64);

    public void ThrowIfStreaming()
    {
        if (Streaming) throw new InvalidOperationException("a turn started with Begin is still running on this agent; Run it to the end or Cancel it first");
    }

    public void AbandonStream()
    {
        if (!Streaming) return;
        Session.AbandonTurn();
        EndStream();
    }

    public void EndStream()
    {
        Streaming = false;
        Record(Session.TurnResult, Calls);
        Log!.Finish(Kind);
    }

    public TurnEvents RunSlice(int version, FrameBudget budget)
    {
        var log = Log!;
        var first = log.Polled;
        if (!Streaming)
        {
            log.Polled = log.Published;
            return new TurnEvents(this, version, first, log.Polled - first);
        }
        var session = Session;
        var started = Stopwatch.GetTimestamp();
        var work = session.TurnWork;
        var limit = budget.MaxMillisecondsPerSlice > 0 ? (long)(budget.MaxMillisecondsPerSlice * Stopwatch.Frequency / 1000.0) : long.MaxValue;
        for (;;)
        {
            var stepStarted = Stopwatch.GetTimestamp();
            var ended = session.StepStreamed(Calls, Reasoning, Response);
            log.Observe(this, final: ended);
            if (ended)
            {
                EndStream();
                break;
            }
            var now = Stopwatch.GetTimestamp();
            if (budget.MaxTokensPerSlice > 0 && session.TurnWork - work >= budget.MaxTokensPerSlice) break;
            if (limit != long.MaxValue && now - started + (now - stepStarted) > limit) break;
        }
        log.Publish();
        log.Polled = log.Published;
        return new TurnEvents(this, version, first, log.Polled - first);
    }
}

public readonly struct NeedleTurn : IEquatable<NeedleTurn>
{
    readonly int slot;
    readonly int generation;
    readonly int version;

    internal NeedleTurn(int slot, int generation, int version)
    {
        this.slot = slot;
        this.generation = generation;
        this.version = version;
    }

    AgentState State
    {
        get
        {
            var state = HandleTable<AgentState>.Get(slot, generation, nameof(NeedleAgent));
            if (state.Version != version) throw new InvalidOperationException("the agent has started another turn since this one; this turn is stale");
            return state;
        }
    }

    public bool IsDone => !State.Streaming;

    public TurnEvents Run(FrameBudget budget) => State.RunSlice(version, budget);

    public TurnEvents Run(int maxTokens) => State.RunSlice(version, FrameBudget.FromTokens(maxTokens));

    public TurnEvents Run(TimeSpan slice) => State.RunSlice(version, FrameBudget.FromMilliseconds(slice.TotalMilliseconds));

    public Answer Answer
    {
        get
        {
            var state = State;
            if (state.Streaming) throw new InvalidOperationException("the turn is still running; call Run until IsDone");
            return new Answer(state, version);
        }
    }

    public void Cancel()
    {
        if (!HandleTable<AgentState>.TryGet(slot, generation, out var state) || state.Version != version) return;
        state.AbandonStream();
    }

    public bool Equals(NeedleTurn other) => slot == other.slot && generation == other.generation && version == other.version;

    public override bool Equals(object? obj) => obj is NeedleTurn other && Equals(other);

    public override int GetHashCode() => (slot * 397) ^ generation ^ (version << 7);

    public static bool operator ==(NeedleTurn left, NeedleTurn right) => left.Equals(right);

    public static bool operator !=(NeedleTurn left, NeedleTurn right) => !left.Equals(right);
}

public readonly ref struct TurnEvents
{
    readonly AgentState state;
    readonly int version;
    readonly int first;

    internal TurnEvents(AgentState state, int version, int first, int count)
    {
        this.state = state;
        this.version = version;
        this.first = first;
        Count = count;
    }

    public int Count { get; }

    public bool IsEmpty => Count == 0;

    public TurnEvent this[int index]
    {
        get
        {
            if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
            TurnEvent.Check(state, version);
            return new TurnEvent(state, version, first + index);
        }
    }

    public bool TryGetEnd(out TurnEvent end)
    {
        if (Count > 0 && this[Count - 1].IsFinal)
        {
            end = this[Count - 1];
            return true;
        }
        end = default;
        return false;
    }

    public Enumerator GetEnumerator() => new(this);

    public ref struct Enumerator
    {
        readonly TurnEvents events;
        int index;

        internal Enumerator(TurnEvents events)
        {
            this.events = events;
            index = -1;
        }

        public bool MoveNext() => ++index < events.Count;

        public TurnEvent Current => events[index];
    }
}

public readonly ref struct TurnEvent
{
    readonly AgentState state;
    readonly int version;
    readonly int index;

    internal TurnEvent(AgentState state, int version, int index)
    {
        this.state = state;
        this.version = version;
        this.index = index;
    }

    internal static void Check(AgentState state, int version)
    {
        if (state == null) throw new InvalidOperationException("this event is empty");
        if (state.Version != version)
        {
            if (state.Disposed) throw new ObjectDisposedException(nameof(NeedleAgent), "the agent behind this event has been disposed");
            throw new InvalidOperationException("the agent has started another turn since this event; read what you need before you ask again");
        }
    }

    TurnRecord Record
    {
        get
        {
            Check(state, version);
            return state.Log!.Records[index];
        }
    }

    public TurnEventKind Kind => Record.Kind;

    public bool IsFinal => Record.Kind >= TurnEventKind.Done;

    public bool IsProvisional => Record.Kind < TurnEventKind.Done;

    public int CallIndex => Record.Call;

    public int Tool => Record.Tool;

    public Utf8Span Name
    {
        get
        {
            var record = Record;
            return record.Tool < 0 || record.Kind is not (TurnEventKind.CallStarted or TurnEventKind.ArgumentProgress or TurnEventKind.CallClosed)
                ? default
                : new Utf8Span(state.ToolName(record.Tool));
        }
    }

    public Utf8Span Arguments
    {
        get
        {
            var record = Record;
            return record.Kind switch
            {
                TurnEventKind.CallClosed => new Utf8Span(new ReadOnlySpan<byte>(state.Log!.Provisional, record.Start, record.Length)),
                TurnEventKind.ArgumentProgress => new Utf8Span(new ReadOnlySpan<byte>(state.Session.CallTextBuffer, record.Start, record.Length)),
                _ => default,
            };
        }
    }

    public Utf8Span Text
    {
        get
        {
            var record = Record;
            return record.Kind switch
            {
                TurnEventKind.Thinking => new Utf8Span(new ReadOnlySpan<byte>(state.Reasoning, record.Start, record.Length)),
                TurnEventKind.Speaking => new Utf8Span(new ReadOnlySpan<byte>(state.Response, record.Start, record.Length)),
                _ => default,
            };
        }
    }

    public Utf8Span TextSoFar
    {
        get
        {
            var record = Record;
            return record.Kind switch
            {
                TurnEventKind.Thinking => new Utf8Span(new ReadOnlySpan<byte>(state.Reasoning, 0, record.Start + record.Length)),
                TurnEventKind.Speaking => new Utf8Span(new ReadOnlySpan<byte>(state.Response, 0, record.Start + record.Length)),
                _ => default,
            };
        }
    }

    public bool IsWithheld => (Record.Flags & TurnRecord.Withheld) != 0;

    public bool IsUngrounded => (Record.Flags & TurnRecord.Ungrounded) != 0;

    public Answer Answer
    {
        get
        {
            if (!IsFinal) throw new InvalidOperationException("only the final event of a turn carries its answer");
            return new Answer(state, version);
        }
    }

    public bool Is(string name) => Name.Equals(name);

    public bool TryGet(string name, out Utf8Span value)
    {
        var found = JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out _);
        value = found ? new Utf8Span(raw) : default;
        return found;
    }

    public bool TryGetInt32(string name, out int value)
    {
        value = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && !isString && Utf8Parser.TryParse(raw, out value, out var used) && used == raw.Length;
    }

    public bool TryGetDouble(string name, out double value)
    {
        value = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && !isString && Utf8Parser.TryParse(raw, out value, out var used) && used == raw.Length;
    }

    public bool TryGetText(string name, Span<byte> destination, out int written)
    {
        written = 0;
        if (!JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) || !isString) return false;
        JsonArgs.UnescapeTruncating(raw, destination, out written);
        return true;
    }

    public override string ToString()
    {
        if (state == null) return "(empty event)";
        var record = Record;
        return record.Kind switch
        {
            TurnEventKind.Thinking or TurnEventKind.Speaking => record.Kind + ": " + Text.ToString(),
            TurnEventKind.CallStarted => "CallStarted #" + record.Call + " " + Name.ToString(),
            TurnEventKind.ArgumentProgress => "ArgumentProgress #" + record.Call + " " + Name.ToString() + " " + Arguments.ToString(),
            TurnEventKind.CallClosed => "CallClosed #" + record.Call + " " + Name.ToString() + "(" + Arguments.ToString() + ")" + (IsWithheld ? " withheld" : ""),
            _ => record.Kind + ": " + Answer.ToString(),
        };
    }
}

public readonly partial struct NeedleAgent
{
    public NeedleTurn Begin(ReadOnlySpan<byte> utf8) => BeginTurn(utf8, false);

    public NeedleTurn Begin(ReadOnlySpan<char> text) => BeginTurn(text, false);

    public NeedleTurn Begin(string text) => BeginTurn((text ?? "").AsSpan(), false);

    public NeedleTurn BeginContinue(ReadOnlySpan<byte> resultJsonUtf8) => BeginTurn(resultJsonUtf8, true);

    public NeedleTurn BeginContinue(string resultJson) => BeginTurn((resultJson ?? "").AsSpan(), true);

    NeedleTurn BeginTurn(ReadOnlySpan<char> text, bool toolResult)
    {
        var state = State;
        state.ThrowIfBusy();
        state.ThrowIfStreaming();
        var count = Encoding.UTF8.GetByteCount(text);
        if (count > state.Input.Length) return BeginTurn(state, default, toolResult, FailureReason.InputTooLong);
        var written = count == 0 ? 0 : Encoding.UTF8.GetBytes(text, state.Input);
        return BeginTurn(state, new ReadOnlySpan<byte>(state.Input, 0, written), toolResult, FailureReason.None);
    }

    NeedleTurn BeginTurn(ReadOnlySpan<byte> utf8, bool toolResult)
    {
        var state = State;
        state.ThrowIfBusy();
        state.ThrowIfStreaming();
        return BeginTurn(state, utf8, toolResult, FailureReason.None);
    }

    NeedleTurn BeginTurn(AgentState state, ReadOnlySpan<byte> utf8, bool toolResult, FailureReason early)
    {
        var log = state.OpenLog();
        state.Invalidate();
        log.Reset();
        if (early != FailureReason.None)
        {
            state.Record(NeedleSession.FailedBeforeRun(early), state.Calls);
            log.Finish(state.Kind);
        }
        else if (state.Session.BeginStreamed(utf8, toolResult)) state.Streaming = true;
        else
        {
            state.Record(state.Session.TurnResult, state.Calls);
            log.Finish(state.Kind);
        }
        return new NeedleTurn(slot, generation, state.Version);
    }

    public bool TryPoll(out TurnEvents events)
    {
        var state = State;
        var log = state.Log;
        var version = state.Mailbox?.PostedVersion ?? 0;
        if (log == null || version == 0 || version != state.Version)
        {
            events = default;
            return false;
        }
        var published = log.Published;
        var from = log.Polled;
        events = new TurnEvents(state, version, from, published - from);
        log.Polled = published;
        return published > from;
    }
}

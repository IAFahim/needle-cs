using System;
using System.Buffers.Text;

namespace Needle;

public enum AnswerKind : byte
{
    Calls,
    Text,
    Refused,
    Declined,
    Failed,
    Cancelled,
}

public enum AnswerWhy : byte
{
    None,
    LowConfidence,
    Ungrounded,
    Declined,
    Cancelled,
    EmptyInput,
    InputTooLong,
    ContextFull,
    CallTooLong,
    GrammarDeadEnd,
    MalformedCalls,
    ToolContextFailed,
    FrameBudget,
    Failed,
    OutOfRange,
}

public readonly ref struct Answer
{
    readonly AgentState state;
    readonly int version;

    internal Answer(AgentState state, int version)
    {
        this.state = state;
        this.version = version;
    }

    AgentState Live
    {
        get
        {
            if (state == null) throw new InvalidOperationException("this answer is empty; get one from NeedleAgent.Ask");
            if (state.Version != version || !state.HasAnswer)
            {
                if (state.Disposed) throw new ObjectDisposedException(nameof(NeedleAgent), "the agent behind this answer has been disposed");
                throw new InvalidOperationException("a later call on the same agent replaced this answer; read what you need before you ask again");
            }
            return state;
        }
    }

    public AnswerKind Kind => Live.Kind;

    public bool Ok => Live.Kind is AnswerKind.Calls or AnswerKind.Text;

    public AnswerWhy Why => Live.Why;

    public CallList Calls
    {
        get
        {
            var live = Live;
            return new CallList(live, version, live.Kind == AnswerKind.Calls ? live.CallCount : 0);
        }
    }

    public CallList Suppressed
    {
        get
        {
            var live = Live;
            return new CallList(live, version, live.Kind == AnswerKind.Refused ? live.CallCount : 0);
        }
    }

    public Utf8Span Text
    {
        get
        {
            var live = Live;
            return new Utf8Span(Trim(new ReadOnlySpan<byte>(live.Response, 0, live.Last.ResponseLength)));
        }
    }

    public Utf8Span Thinking
    {
        get
        {
            var live = Live;
            return new Utf8Span(Trim(new ReadOnlySpan<byte>(live.Reasoning, 0, live.Last.ReasoningLength)));
        }
    }

    public float Confidence => Live.Last.Confidence;

    public Utf8Span Ungrounded => new(Live.Ungrounded);

    public Reply Details => Live.Last;

    public CallList.Enumerator GetEnumerator() => Calls.GetEnumerator();

    public override string ToString()
    {
        if (state == null) return "(empty answer)";
        var live = Live;
        return live.Kind switch
        {
            AnswerKind.Calls => $"{Calls.Count} call(s), confidence {live.Last.Confidence:0.00}",
            AnswerKind.Text => Text.ToString(),
            _ => $"{live.Kind}: {live.Why}",
        };
    }

    static ReadOnlySpan<byte> Trim(ReadOnlySpan<byte> text)
    {
        var start = 0;
        var end = text.Length;
        while (start < end && IsSpace(text[start])) start++;
        while (end > start && IsSpace(text[end - 1])) end--;
        return text.Slice(start, end - start);
    }

    static bool IsSpace(byte b) => b is (byte)' ' or (byte)'\n' or (byte)'\r' or (byte)'\t';
}

public readonly ref struct CallList
{
    readonly AgentState state;
    readonly int version;

    internal CallList(AgentState state, int version, int count)
    {
        this.state = state;
        this.version = version;
        Count = count;
    }

    public int Count { get; }

    public bool IsEmpty => Count == 0;

    public Call this[int index]
    {
        get
        {
            if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
            return new Call(state, version, index);
        }
    }

    public Enumerator GetEnumerator() => new(this);

    public ref struct Enumerator
    {
        readonly CallList list;
        int index;

        internal Enumerator(CallList list)
        {
            this.list = list;
            index = -1;
        }

        public bool MoveNext() => ++index < list.Count;

        public Call Current => list[index];
    }
}

public readonly ref struct Call
{
    readonly AgentState state;
    readonly int version;

    internal Call(AgentState state, int version, int index)
    {
        this.state = state;
        this.version = version;
        Index = index;
    }

    public int Index { get; }

    CallSpan Span
    {
        get
        {
            if (state.Version != version || !state.HasAnswer)
                throw new InvalidOperationException("a later call on the same agent replaced this call; read what you need before you ask again");
            return state.CallAt(Index);
        }
    }

    public Utf8Span Name => new(state.ToolName(Span.Tool));

    public int Tool => Span.Tool;

    public Utf8Span Arguments
    {
        get
        {
            var span = Span;
            return new Utf8Span(new ReadOnlySpan<byte>(state.CallSource, span.ArgumentsStart, span.ArgumentsLength));
        }
    }

    public bool Is(string name) => Name.Equals(name);

    public bool Is(ReadOnlySpan<byte> nameUtf8) => Name.Equals(nameUtf8);

    public bool TryGet(string name, out Utf8Span value) => Found(JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out _), raw, out value);

    public bool TryGet(ReadOnlySpan<byte> nameUtf8, out Utf8Span value) => Found(JsonArgs.TryFind(Arguments.Bytes, nameUtf8, out var raw, out _), raw, out value);

    public bool TryGetInt32(string name, out int value)
    {
        value = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && !isString && Utf8Parser.TryParse(raw, out value, out var used) && used == raw.Length;
    }

    public bool TryGetInt64(string name, out long value)
    {
        value = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && !isString && Utf8Parser.TryParse(raw, out value, out var used) && used == raw.Length;
    }

    public bool TryGetDouble(string name, out double value)
    {
        value = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && !isString && Utf8Parser.TryParse(raw, out value, out var used) && used == raw.Length;
    }

    public bool TryGetSingle(string name, out float value)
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

    public bool Is<TArgs>(out TArgs args) where TArgs : struct, IToolArgs<TArgs>
    {
        var reader = default(TArgs);
        if (!Name.Equals(reader.ToolName))
        {
            args = default;
            return false;
        }
        return reader.TryRead(this, out args);
    }

    public bool TryGetBoolean(string name, out bool value)
    {
        value = false;
        if (!JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) || isString) return false;
        if (raw.SequenceEqual("true"u8)) { value = true; return true; }
        return raw.SequenceEqual("false"u8);
    }

    public bool TryGetString(string name, Span<byte> destination, out int written)
    {
        written = 0;
        return JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) && isString && JsonArgs.TryUnescape(raw, destination, out written);
    }

    public string? GetString(string name)
    {
        if (!JsonArgs.TryFind(Arguments.Bytes, name.AsSpan(), out var raw, out var isString) || !isString) return null;
        var buffer = new byte[raw.Length];
        return JsonArgs.TryUnescape(raw, buffer, out var written) ? System.Text.Encoding.UTF8.GetString(buffer, 0, written) : null;
    }

    public override string ToString() => Name.ToString() + "(" + Arguments.ToString() + ")";

    static bool Found(bool found, ReadOnlySpan<byte> raw, out Utf8Span value)
    {
        value = found ? new Utf8Span(raw) : default;
        return found;
    }
}

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;

namespace Needle;

public enum HearingKind : byte
{
    SpeechStarted,
    Partial,
    CallReady,
    Unsure,
    Done,
}

public struct ListenOptions
{
    public int Threads { get; set; }

    public string? Language { get; set; }

    public double PartialSeconds { get; set; }

    public double EndpointSeconds { get; set; }

    public double MaxWindowSeconds { get; set; }

    public float UnsureBelow { get; set; }

    public double RingSeconds { get; set; }

    public bool PushToTalk { get; set; }
}

internal interface ISampleSink
{
    bool Write(ReadOnlySpan<float> samples);
}

internal sealed class AudioRing
{
    readonly float[] buffer;
    long written;
    long read;
    long dropped;

    public AudioRing(int capacity) => buffer = new float[Math.Max(1, capacity)];

    public long Dropped => Interlocked.Read(ref dropped);

    public int Available => (int)(Volatile.Read(ref written) - read);

    public int Write(ReadOnlySpan<float> samples)
    {
        var head = written;
        var room = buffer.Length - (int)(head - Volatile.Read(ref read));
        var take = Math.Min(room, samples.Length);
        for (var i = 0; i < take; )
        {
            var at = (int)((head + i) % buffer.Length);
            var run = Math.Min(take - i, buffer.Length - at);
            samples.Slice(i, run).CopyTo(buffer.AsSpan(at, run));
            i += run;
        }
        Volatile.Write(ref written, head + take);
        if (take < samples.Length) Interlocked.Add(ref dropped, samples.Length - take);
        return take;
    }

    public int Drain<TSink>(TSink sink, int max) where TSink : ISampleSink
    {
        var available = (int)Math.Min(max, Volatile.Read(ref written) - read);
        var done = 0;
        while (done < available)
        {
            var at = (int)((read + done) % buffer.Length);
            var run = Math.Min(available - done, buffer.Length - at);
            sink.Write(new ReadOnlySpan<float>(buffer, at, run));
            done += run;
        }
        Volatile.Write(ref read, read + done);
        return done;
    }
}

internal enum VoicePhase : byte { Listening, Thinking }

internal struct HearingRecord
{
    public HearingKind Kind;
    public int TurnRecord;
}

internal sealed class VoiceState
{
    public readonly NeedleAgent Agent;
    public readonly AgentState AgentState;
    public readonly ModelState Speech;
    public readonly Whistle Whistle;
    public readonly SpeechStream Stream;
    public readonly AudioRing Ring;
    public readonly ListenOptions Options;
    readonly List<string> keywords;
    readonly byte[] committedText;
    readonly WordSlice[] committedWords;
    readonly byte[] pendingText;
    readonly WordSlice[] pendingWords;
    public readonly byte[] Heard;
    public readonly byte[] Shown;
    public int HeardLength;
    public int ShownLength;
    public int CommittedShown;
    public bool HeardTruncated;
    public double Lowest = 1;
    public double LowestShown = 1;
    public int HeardWords;
    public bool Started;
    public VoicePhase Phase;
    public NeedleTurn Turn;
    public int TurnVersion;
    public bool HasAnswer;
    readonly HearingRecord[] queue;
    int queueHead;
    int queueCount;
    public int Stamp;
    public bool Disposed;

    public VoiceState(NeedleAgent agent, AgentState agentState, ModelState speech, in ListenOptions options)
    {
        Agent = agent;
        AgentState = agentState;
        Speech = speech;
        Options = options;
        var session = agentState.Session;
        var policy = options.Threads > 0 ? session.Threading.WithThreads(options.Threads) : session.Threading;
        Whistle = new Whistle(speech.Model, policy) { BeamWidth = 1 };
        try
        {
            keywords = VoiceSession.EnumValues(session.ToolSet);
            Stream = new SpeechStream(Whistle, options.Language, keywords, Whistle.MaxSeconds);
            if (options.PartialSeconds > 0) Stream.PartialSeconds = options.PartialSeconds;
            Stream.EndpointSeconds = options.PushToTalk ? 0 : options.EndpointSeconds > 0 ? options.EndpointSeconds : 0.7;
            if (options.MaxWindowSeconds > 0) Stream.MaxWindowSeconds = Math.Min(options.MaxWindowSeconds, Whistle.MaxSeconds - 1);
            Ring = new AudioRing((int)((options.RingSeconds > 0 ? options.RingSeconds : 10) * Wav.SampleRate));
            var words = Whistle.MaxTranscriptTokens + 1;
            committedText = new byte[Whistle.MaxTranscriptTokens * 64];
            committedWords = new WordSlice[words];
            pendingText = new byte[Whistle.MaxTranscriptTokens * 64];
            pendingWords = new WordSlice[words];
            Heard = new byte[session.MaxInputBytes];
            Shown = new byte[session.MaxInputBytes];
            queue = new HearingRecord[agentState.OpenLog().Records.Length + 4];
        }
        catch
        {
            Whistle.Dispose();
            throw;
        }
    }

    public HearingRecord Queued(int index) => queue[index];

    void Enqueue(HearingKind kind, int turnRecord = -1)
    {
        if (queueCount < queue.Length) queue[queueCount++] = new HearingRecord { Kind = kind, TurnRecord = turnRecord };
    }

    bool TryDequeue(out int index)
    {
        if (queueHead < queueCount)
        {
            index = queueHead++;
            return true;
        }
        queueHead = queueCount = 0;
        index = -1;
        return false;
    }

    public void Drain() => Ring.Drain(Stream, Stream.Room);

    public int Step(FrameBudget budget)
    {
        Stamp = Stamp == int.MaxValue ? 1 : Stamp + 1;
        if (TryDequeue(out var queued)) return queued;
        Drain();
        var started = Stopwatch.GetTimestamp();
        var limit = budget.MaxMillisecondsPerSlice > 0 ? (long)(budget.MaxMillisecondsPerSlice * Stopwatch.Frequency / 1000.0) : long.MaxValue;
        var units = 0;
        for (;;)
        {
            if (!Started && Stream.HasSpeech && Phase == VoicePhase.Listening)
            {
                Started = true;
                ResetHeard();
                Enqueue(HearingKind.SpeechStarted);
                return Next();
            }
            var stepStarted = Stopwatch.GetTimestamp();
            if (Phase == VoicePhase.Thinking) units += Think(budget, units, started, limit);
            else if (Stream.Running)
            {
                units++;
                if (Stream.Step()) Heard_(Stream.Finish(committedText, committedWords, pendingText, pendingWords));
            }
            else
            {
                var kind = Stream.Due(final: false);
                if (kind == SpeechPassKind.None) return -1;
                if (!Stream.Begin(kind)) Heard_(Stream.Finish(committedText, committedWords, pendingText, pendingWords));
            }
            if (queueCount > 0) return Next();
            var now = Stopwatch.GetTimestamp();
            if (budget.MaxTokensPerSlice > 0 && units >= budget.MaxTokensPerSlice) return -1;
            if (limit != long.MaxValue && now - started + (now - stepStarted) > limit) return -1;
        }
    }

    int Next() => TryDequeue(out var index) ? index : -1;

    int Think(FrameBudget budget, int units, long started, long limit)
    {
        var session = AgentState.Session;
        var work = session.TurnWork;
        var tokens = budget.MaxTokensPerSlice > 0 ? Math.Max(1, budget.MaxTokensPerSlice - units) : 0;
        var ms = limit == long.MaxValue ? 0 : Math.Max(0.001, (limit - (Stopwatch.GetTimestamp() - started)) * 1000.0 / Stopwatch.Frequency);
        var log = AgentState.Log!;
        var first = log.Polled;
        var events = Turn.Run(new FrameBudget(tokens, ms));
        for (var i = 0; i < events.Count; i++)
        {
            var e = events[i];
            if (e.Kind == TurnEventKind.CallClosed && !e.IsWithheld) Enqueue(HearingKind.CallReady, first + i);
        }
        var spent = Math.Max(1, session.TurnWork - work);
        if (Turn.IsDone)
        {
            HasAnswer = true;
            var kind = AgentState.Kind;
            var unsure = kind == AnswerKind.Refused || (Options.UnsureBelow > 0 && Lowest < Options.UnsureBelow);
            Enqueue(unsure ? HearingKind.Unsure : HearingKind.Done);
            EndUtterance();
        }
        return spent;
    }

    void Heard_(StreamDelta delta)
    {
        Append(Heard, ref HeardLength, committedText, committedWords, delta.CommittedWords, ref Lowest);
        HeardWords += delta.CommittedWords;
        if (!delta.Final)
        {
            Heard.AsSpan(0, HeardLength).CopyTo(Shown);
            ShownLength = HeardLength;
            CommittedShown = HeardLength;
            LowestShown = Lowest;
            Append(Shown, ref ShownLength, pendingText, pendingWords, delta.PendingWords, ref LowestShown);
            if (ShownLength > 0) Enqueue(HearingKind.Partial);
            return;
        }
        Heard.AsSpan(0, HeardLength).CopyTo(Shown);
        ShownLength = CommittedShown = HeardLength;
        LowestShown = Lowest;
        if (HeardLength == 0)
        {
            HasAnswer = false;
            Enqueue(HearingKind.Unsure);
            EndUtterance();
            return;
        }
        HasAnswer = false;
        Turn = Agent.Begin(new ReadOnlySpan<byte>(Heard, 0, HeardLength));
        TurnVersion = AgentState.Version;
        Phase = VoicePhase.Thinking;
    }

    void Append(byte[] destination, ref int length, byte[] text, WordSlice[] words, int count, ref double lowest)
    {
        for (var i = 0; i < count; i++)
        {
            var w = words[i];
            var need = (length > 0 ? 1 : 0) + w.Utf8Length;
            if (length + need > destination.Length)
            {
                HeardTruncated = true;
                return;
            }
            if (length > 0) destination[length++] = (byte)' ';
            new ReadOnlySpan<byte>(text, w.Utf8Offset, w.Utf8Length).CopyTo(destination.AsSpan(length));
            length += w.Utf8Length;
            if (w.Probability < lowest) lowest = w.Probability;
        }
    }

    void EndUtterance()
    {
        Phase = VoicePhase.Listening;
        Started = false;
    }

    public void ResetHeard()
    {
        HeardLength = ShownLength = CommittedShown = 0;
        HeardWords = 0;
        Lowest = LowestShown = 1;
        HeardTruncated = false;
    }

    public void Cancel()
    {
        if (Phase == VoicePhase.Thinking) Turn.Cancel();
        Phase = VoicePhase.Listening;
        Started = false;
        HasAnswer = false;
        Stream.Clear();
        queueHead = queueCount = 0;
        ResetHeard();
    }
}

public readonly struct NeedleVoice : IDisposable, IEquatable<NeedleVoice>
{
    readonly int slot;
    readonly int generation;

    internal NeedleVoice(int slot, int generation)
    {
        this.slot = slot;
        this.generation = generation;
    }

    internal VoiceState State => HandleTable<VoiceState>.Get(slot, generation, nameof(NeedleVoice));

    public bool IsOpen => HandleTable<VoiceState>.TryGet(slot, generation, out _);

    public NeedleAgent Agent => State.Agent;

    public int Write(ReadOnlySpan<float> pcm16k) => State.Ring.Write(pcm16k);

    public long DroppedSamples => State.Ring.Dropped;

    public bool IsBusy
    {
        get
        {
            var state = State;
            return state.Phase == VoicePhase.Thinking || state.Started || state.Stream.Running;
        }
    }

    public void Hold()
    {
        var state = State;
        state.Drain();
        state.Stream.Hold();
    }

    public void Release()
    {
        var state = State;
        state.Drain();
        state.Stream.Release();
    }

    public void EndPhrase()
    {
        var state = State;
        state.Drain();
        state.Stream.EndPhrase();
    }

    public bool Step(FrameBudget budget, out Hearing hearing)
    {
        var state = State;
        var index = state.Step(budget);
        hearing = index < 0 ? default : new Hearing(state, state.Stamp, index);
        return index >= 0;
    }

    public bool Step(TimeSpan slice, out Hearing hearing) => Step(FrameBudget.FromMilliseconds(slice.TotalMilliseconds), out hearing);

    public bool Step(out Hearing hearing) => Step(FrameBudget.Unlimited, out hearing);

    public void Cancel() => State.Cancel();

    public void Dispose()
    {
        var state = HandleTable<VoiceState>.Remove(slot, generation);
        if (state == null) return;
        state.Disposed = true;
        if (state.Phase == VoicePhase.Thinking && state.Agent.IsOpen) state.Turn.Cancel();
        state.Whistle.Dispose();
        state.Speech.Release();
    }

    public bool Equals(NeedleVoice other) => slot == other.slot && generation == other.generation;

    public override bool Equals(object? obj) => obj is NeedleVoice other && Equals(other);

    public override int GetHashCode() => (slot * 397) ^ generation;

    public static bool operator ==(NeedleVoice left, NeedleVoice right) => left.Equals(right);

    public static bool operator !=(NeedleVoice left, NeedleVoice right) => !left.Equals(right);
}

public readonly ref struct Hearing
{
    readonly VoiceState state;
    readonly int stamp;
    readonly int index;

    internal Hearing(VoiceState state, int stamp, int index)
    {
        this.state = state;
        this.stamp = stamp;
        this.index = index;
    }

    VoiceState State
    {
        get
        {
            if (state == null) throw new InvalidOperationException("this hearing is empty");
            if (state.Disposed) throw new ObjectDisposedException(nameof(NeedleVoice));
            if (state.Stamp != stamp) throw new InvalidOperationException("the voice has stepped since this hearing; read what you need before the next Step");
            return state;
        }
    }

    public HearingKind Kind => State.Queued(index).Kind;

    public Utf8Span Transcript
    {
        get
        {
            var s = State;
            return new Utf8Span(new ReadOnlySpan<byte>(s.Shown, 0, s.ShownLength));
        }
    }

    public Utf8Span Committed
    {
        get
        {
            var s = State;
            return new Utf8Span(new ReadOnlySpan<byte>(s.Shown, 0, s.CommittedShown));
        }
    }

    public double LowestWordConfidence => State.LowestShown;

    public TurnEvent Call
    {
        get
        {
            var s = State;
            var record = s.Queued(index);
            if (record.Kind != HearingKind.CallReady) throw new InvalidOperationException("only a CallReady hearing has a call");
            return new TurnEvent(s.AgentState, s.TurnVersion, record.TurnRecord);
        }
    }

    public bool HasAnswer
    {
        get
        {
            var s = State;
            var kind = s.Queued(index).Kind;
            return s.HasAnswer && kind is HearingKind.Done or HearingKind.Unsure;
        }
    }

    public Answer Answer
    {
        get
        {
            if (!HasAnswer) throw new InvalidOperationException("this hearing has no answer; check HasAnswer");
            return new Answer(state.AgentState, state.TurnVersion);
        }
    }

    public override string ToString() => state == null ? "" : Kind + ": " + Transcript.ToString();
}

public readonly partial struct NeedleAgent
{
    public NeedleVoice Listen(NeedleModel speech, in ListenOptions options = default)
    {
        var state = State;
        var model = speech.State;
        model.AddReference();
        VoiceState voice;
        try
        {
            voice = new VoiceState(this, state, model, options);
        }
        catch
        {
            model.Release();
            throw;
        }
        HandleTable<VoiceState>.Add(voice, out var voiceSlot, out var voiceGeneration);
        return new NeedleVoice(voiceSlot, voiceGeneration);
    }
}

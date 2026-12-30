using System;
using System.Collections.Generic;
using System.Text;

namespace Needle;

public enum TranscriptKind : byte
{
    Speech,
    Silence,
    Failed,
    Cancelled,
}

public enum TranscriptWhy : byte
{
    None,
    Silence,
    Cancelled,
    UnknownLanguage,
    InputTooLong,
    BadSampleRate,
    Failed,
}

internal sealed partial class TranscriberState
{
    public readonly ModelState Model;
    public readonly Whistle Whistle;
    public readonly byte[] Text;
    public readonly WordSlice[] Words;
    public readonly float[] Resampled;
    public readonly byte[][] LanguagesUtf8;
    public readonly bool WantWords;
    public IReadOnlyList<string>? Keywords;
    public int Version;
    public bool Disposed;
    public bool HasResult;
    public SpeechSpan Last;
    public TranscriptKind Kind;
    public TranscriptWhy Why;
    public int LanguageIndex = -1;
    public double AudioSeconds;

    public TranscriberState(ModelState model, in TranscriberOptions options)
    {
        Model = model;
        Whistle = new Whistle(model.Model, options.Policy);
        try
        {
            Whistle.BeamWidth = options.Beam;
            WantWords = options.Words == Toggle.On;
            Text = new byte[options.TextBytes];
            Words = WantWords ? new WordSlice[Math.Max(64, options.TextBytes / 2)] : Array.Empty<WordSlice>();
            Resampled = new float[options.Seconds * Wav.SampleRate];
            var languages = Whistle.Languages;
            LanguagesUtf8 = new byte[languages.Count][];
            for (var i = 0; i < languages.Count; i++) LanguagesUtf8[i] = Encoding.UTF8.GetBytes(languages[i]);
        }
        catch
        {
            Whistle.Dispose();
            throw;
        }
    }

    public int FindLanguage(ReadOnlySpan<byte> code)
    {
        for (var i = 0; i < LanguagesUtf8.Length; i++)
            if (code.SequenceEqual(LanguagesUtf8[i])) return i;
        return -1;
    }

    public void Invalidate()
    {
        Version = Version == int.MaxValue ? 1 : Version + 1;
        HasResult = false;
    }

    public void Fail(TranscriptWhy why, double seconds)
    {
        Last = default;
        LanguageIndex = -1;
        AudioSeconds = seconds;
        Kind = TranscriptKind.Failed;
        Why = why;
        HasResult = true;
    }

    public void Record(in SpeechSpan span, double seconds, bool cancelled)
    {
        Last = span;
        AudioSeconds = seconds;
        LanguageIndex = -1;
        if (span.Language != null)
            for (var i = 0; i < Whistle.Languages.Count; i++)
                if (ReferenceEquals(Whistle.Languages[i], span.Language) || Whistle.Languages[i] == span.Language) { LanguageIndex = i; break; }
        if (cancelled) (Kind, Why) = (TranscriptKind.Cancelled, TranscriptWhy.Cancelled);
        else if (span.Utf8Length == 0 && span.Truncated) (Kind, Why) = (TranscriptKind.Failed, TranscriptWhy.Failed);
        else if (span.Utf8Length == 0) (Kind, Why) = (TranscriptKind.Silence, TranscriptWhy.Silence);
        else (Kind, Why) = (TranscriptKind.Speech, TranscriptWhy.None);
        HasResult = true;
    }
}

public readonly partial struct Transcriber : IDisposable, IEquatable<Transcriber>
{
    readonly int slot;
    readonly int generation;

    Transcriber(int slot, int generation)
    {
        this.slot = slot;
        this.generation = generation;
    }

    public static Transcriber Open(string modelPath, in TranscriberOptions options = default)
    {
        using var model = SpeechModel.Open(modelPath);
        return model.Transcriber(options);
    }

    internal static Transcriber Create(ModelState model, in TranscriberOptions options)
    {
        model.AddReference();
        TranscriberState state;
        try
        {
            state = new TranscriberState(model, options);
        }
        catch
        {
            model.Release();
            throw;
        }
        HandleTable<TranscriberState>.Add(state, out var slot, out var generation);
        return new Transcriber(slot, generation);
    }

    public bool IsOpen => HandleTable<TranscriberState>.TryGet(slot, generation, out _);

    TranscriberState State => HandleTable<TranscriberState>.Get(slot, generation, nameof(Transcriber));

    TranscriberState Idle
    {
        get
        {
            var state = State;
            if (state.Mailbox is { Busy: true }) throw new InvalidOperationException("a posted transcription is still running on this transcriber; TryTake it first");
            return state;
        }
    }

    public Whistle Engine => State.Whistle;

    public int LanguageCount => State.LanguagesUtf8.Length;

    public Utf8Span Language(int index) => new(State.LanguagesUtf8[index]);

    public Transcript Transcribe(ReadOnlySpan<float> pcm16k) => Transcribe(pcm16k, ReadOnlySpan<byte>.Empty);

    public Transcript Transcribe(ReadOnlySpan<float> pcm16k, ReadOnlySpan<byte> language)
    {
        var state = Idle;
        var seconds = pcm16k.Length / (double)Wav.SampleRate;
        var index = -1;
        if (!language.IsEmpty && (index = state.FindLanguage(language)) < 0)
        {
            state.Invalidate();
            state.Fail(TranscriptWhy.UnknownLanguage, seconds);
            return new Transcript(state, state.Version);
        }
        if (pcm16k.Length > state.Resampled.Length)
        {
            state.Invalidate();
            state.Fail(TranscriptWhy.InputTooLong, seconds);
            return new Transcript(state, state.Version);
        }
        return Run(state, pcm16k, index, seconds);
    }

    public Transcript Transcribe(ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> language = default)
    {
        var state = Idle;
        if (sampleRate == Wav.SampleRate) return Transcribe(pcm, language);
        var seconds = sampleRate > 0 ? pcm.Length / (double)sampleRate : 0;
        if (sampleRate < 1000 || sampleRate > 768000)
        {
            state.Invalidate();
            state.Fail(TranscriptWhy.BadSampleRate, seconds);
            return new Transcript(state, state.Version);
        }
        var length = Wav.ResampledLength(pcm.Length, sampleRate, Wav.SampleRate);
        if (length > state.Resampled.Length)
        {
            state.Invalidate();
            state.Fail(TranscriptWhy.InputTooLong, seconds);
            return new Transcript(state, state.Version);
        }
        Wav.Resample(pcm, sampleRate, Wav.SampleRate, state.Resampled);
        return Transcribe(new ReadOnlySpan<float>(state.Resampled, 0, length), language);
    }

    public void SetKeywords(params string[]? keywords)
    {
        var state = Idle;
        state.Invalidate();
        state.Keywords = keywords == null || keywords.Length == 0 ? null : (string[])keywords.Clone();
    }

    public void Cancel()
    {
        if (!HandleTable<TranscriberState>.TryGet(slot, generation, out var state)) return;
        state.Mailbox?.Cancel();
        state.Whistle.Cancel();
    }

    public void WarmUp()
    {
        var state = Idle;
        Span<float> noise = stackalloc float[Wav.SampleRate / 2];
        var seed = 12345u;
        for (var i = 0; i < noise.Length; i++)
        {
            seed = seed * 1664525u + 1013904223u;
            noise[i] = ((seed >> 9) / (float)(1 << 23) - 0.5f) * 0.02f;
        }
        Run(state, noise, -1, noise.Length / (double)Wav.SampleRate);
        state.Invalidate();
    }

    public void Dispose()
    {
        var state = HandleTable<TranscriberState>.Remove(slot, generation);
        if (state == null) return;
        try
        {
            state.StopMailbox();
        }
        finally
        {
            state.Invalidate();
            state.Disposed = true;
        }
        try
        {
            state.Whistle.Dispose();
        }
        finally
        {
            state.Model.Release();
        }
    }

    internal static Transcript Run(TranscriberState state, ReadOnlySpan<float> pcm, int language, double seconds)
    {
        state.Invalidate();
        SpeechSpan span;
        try
        {
            span = state.Whistle.TranscribeUtf8(pcm, state.Text, state.Words, language < 0 ? null : state.Whistle.Languages[language], state.Keywords);
        }
        catch (InvalidOperationException)
        {
            throw;
        }
        catch (Exception)
        {
            state.Fail(TranscriptWhy.Failed, seconds);
            return new Transcript(state, state.Version);
        }
        state.Record(span, seconds, state.Whistle.WasCancelled);
        return new Transcript(state, state.Version);
    }

    public bool Equals(Transcriber other) => slot == other.slot && generation == other.generation;

    public override bool Equals(object? obj) => obj is Transcriber other && Equals(other);

    public override int GetHashCode() => (slot * 397) ^ generation;

    public static bool operator ==(Transcriber left, Transcriber right) => left.Equals(right);

    public static bool operator !=(Transcriber left, Transcriber right) => !left.Equals(right);
}

public readonly ref struct Transcript
{
    readonly TranscriberState state;
    readonly int version;

    internal Transcript(TranscriberState state, int version)
    {
        this.state = state;
        this.version = version;
    }

    TranscriberState Live
    {
        get
        {
            if (state == null) throw new InvalidOperationException("this transcript is empty; get one from Transcriber.Transcribe");
            if (state.Version != version || !state.HasResult)
            {
                if (state.Disposed) throw new ObjectDisposedException(nameof(Transcriber), "the transcriber behind this transcript has been disposed");
                throw new InvalidOperationException("a later call on the same transcriber replaced this transcript; read what you need before you transcribe again");
            }
            return state;
        }
    }

    public TranscriptKind Kind => Live.Kind;

    public bool Ok => Live.Kind == TranscriptKind.Speech;

    public TranscriptWhy Why => Live.Why;

    public Utf8Span Text
    {
        get
        {
            var live = Live;
            return new Utf8Span(new ReadOnlySpan<byte>(live.Text, 0, live.Last.Utf8Length));
        }
    }

    public Utf8Span Language
    {
        get
        {
            var live = Live;
            return live.LanguageIndex < 0 ? default : new Utf8Span(live.LanguagesUtf8[live.LanguageIndex]);
        }
    }

    public bool Truncated => Live.Last.Truncated;

    public WordList Words
    {
        get
        {
            var live = Live;
            return new WordList(live, version, live.Last.WordCount);
        }
    }

    public double AudioSeconds => Live.AudioSeconds;

    public double EncodeMs => Live.Last.EncodeMs;

    public double TimeToFirstTokenMs => Live.Last.TimeToFirstTokenMs;

    public double DecodeTps => Live.Last.DecodeTps;

    public WordList.Enumerator GetEnumerator() => Words.GetEnumerator();

    public override string ToString()
    {
        if (state == null) return "(empty transcript)";
        var live = Live;
        return live.Kind == TranscriptKind.Speech ? Text.ToString() : $"{live.Kind}: {live.Why}";
    }

    internal static TranscriberState Check(TranscriberState state, int version)
    {
        if (state.Version != version || !state.HasResult)
            throw new InvalidOperationException("a later call on the same transcriber replaced this transcript; read what you need before you transcribe again");
        return state;
    }
}

public readonly ref struct SpokenWord
{
    internal SpokenWord(Utf8Span text, double start, double end, float probability)
    {
        Text = text;
        Start = start;
        End = end;
        Probability = probability;
    }

    public Utf8Span Text { get; }

    public double Start { get; }

    public double End { get; }

    public float Probability { get; }

    public override string ToString() => Text.ToString();
}

public readonly ref struct WordList
{
    readonly TranscriberState state;
    readonly int version;

    internal WordList(TranscriberState state, int version, int count)
    {
        this.state = state;
        this.version = version;
        Count = count;
    }

    public int Count { get; }

    public SpokenWord this[int index]
    {
        get
        {
            if ((uint)index >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(index));
            var live = Transcript.Check(state, version);
            var w = live.Words[index];
            return new SpokenWord(new Utf8Span(new ReadOnlySpan<byte>(live.Text, w.Utf8Offset, w.Utf8Length)), w.Start, w.End, (float)w.Probability);
        }
    }

    public Enumerator GetEnumerator() => new(this);

    public ref struct Enumerator
    {
        readonly WordList list;
        int index;

        internal Enumerator(WordList list)
        {
            this.list = list;
            index = -1;
        }

        public bool MoveNext() => ++index < list.Count;

        public SpokenWord Current => list[index];
    }
}

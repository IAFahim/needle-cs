using System;
using System.Threading;

namespace Needle;

internal sealed partial class TranscriberState
{
    public TranscriberMailbox? Mailbox;

    public TranscriberMailbox OpenMailbox() => Mailbox ??= new TranscriberMailbox(this);

    public void StopMailbox() => Mailbox?.Stop();
}

internal sealed class TranscriberMailbox
{
    const int Idle = 0, Queued = 1, Running = 2, Done = 3;

    readonly TranscriberState state;
    readonly Thread thread;
    readonly ManualResetEventSlim wake = new(false);
    readonly ManualResetEventSlim finished = new(true);
    int phase;
    int resultVersion;
    int length;
    int language;
    double seconds;
    volatile bool stopping;
    volatile bool cancelQueued;

    public TranscriberMailbox(TranscriberState state)
    {
        this.state = state;
        thread = new Thread(Loop) { IsBackground = true, Name = "Needle transcriber" };
        thread.Start();
    }

    public bool Busy => Volatile.Read(ref phase) is Queued or Running;

    public bool TryPost(ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> code)
    {
        if (Busy) return false;
        var audioSeconds = sampleRate > 0 ? pcm.Length / (double)sampleRate : 0;
        var index = -1;
        if (!code.IsEmpty && (index = state.FindLanguage(code)) < 0) return Refuse(TranscriptWhy.UnknownLanguage, audioSeconds);
        if (sampleRate < 1000 || sampleRate > 768000) return Refuse(TranscriptWhy.BadSampleRate, audioSeconds);
        var count = sampleRate == Wav.SampleRate ? pcm.Length : Wav.ResampledLength(pcm.Length, sampleRate, Wav.SampleRate);
        if (count > state.Resampled.Length) return Refuse(TranscriptWhy.InputTooLong, audioSeconds);
        if (sampleRate == Wav.SampleRate) pcm.CopyTo(state.Resampled);
        else Wav.Resample(pcm, sampleRate, Wav.SampleRate, state.Resampled);
        state.Invalidate();
        cancelQueued = false;
        length = count;
        language = index;
        seconds = audioSeconds;
        finished.Reset();
        Volatile.Write(ref phase, Queued);
        wake.Set();
        return true;
    }

    bool Refuse(TranscriptWhy why, double audioSeconds)
    {
        state.Invalidate();
        state.Fail(why, audioSeconds);
        Volatile.Write(ref resultVersion, state.Version);
        Volatile.Write(ref phase, Done);
        return true;
    }

    public void Cancel() => cancelQueued = true;

    public bool TryTake(out int version)
    {
        version = 0;
        if (Volatile.Read(ref phase) != Done) return false;
        var completed = Volatile.Read(ref resultVersion);
        Volatile.Write(ref phase, Idle);
        if (completed == 0 || completed != state.Version || !state.HasResult) return false;
        version = completed;
        return true;
    }

    public bool WaitForResult()
    {
        var current = Volatile.Read(ref phase);
        if (current == Idle) return false;
        finished.Wait();
        return true;
    }

    public void Stop()
    {
        if (stopping) return;
        stopping = true;
        cancelQueued = true;
        state.Whistle.Cancel();
        wake.Set();
        if (Thread.CurrentThread != thread) thread.Join();
        wake.Dispose();
        finished.Dispose();
    }

    void Loop()
    {
        while (true)
        {
            wake.Wait();
            wake.Reset();
            if (stopping) return;
            if (Volatile.Read(ref phase) != Queued) continue;
            Volatile.Write(ref phase, Running);
            if (cancelQueued)
            {
                state.Record(default, seconds, true);
            }
            else
            {
                try
                {
                    Transcriber.Run(state, new ReadOnlySpan<float>(state.Resampled, 0, length), language, seconds);
                }
                catch
                {
                    state.Invalidate();
                    state.Fail(TranscriptWhy.Failed, seconds);
                }
            }
            Volatile.Write(ref resultVersion, state.Version);
            Volatile.Write(ref phase, Done);
            finished.Set();
            if (stopping) return;
        }
    }
}

public readonly partial struct Transcriber
{
    public bool TryPost(ReadOnlySpan<float> pcm16k) => State.OpenMailbox().TryPost(pcm16k, Wav.SampleRate, default);

    public bool TryPost(ReadOnlySpan<float> pcm16k, ReadOnlySpan<byte> language) => State.OpenMailbox().TryPost(pcm16k, Wav.SampleRate, language);

    public bool TryPost(ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> language = default) => State.OpenMailbox().TryPost(pcm, sampleRate, language);

    public void Post(ReadOnlySpan<float> pcm16k)
    {
        if (!TryPost(pcm16k)) throw Running();
    }

    public void Post(ReadOnlySpan<float> pcm16k, ReadOnlySpan<byte> language)
    {
        if (!TryPost(pcm16k, language)) throw Running();
    }

    public void Post(ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> language = default)
    {
        if (!TryPost(pcm, sampleRate, language)) throw Running();
    }

    public bool IsBusy => State.Mailbox is { } mailbox && mailbox.Busy;

    public bool TryTake(out Transcript transcript)
    {
        var state = State;
        if (state.Mailbox is { } mailbox && mailbox.TryTake(out var version))
        {
            transcript = new Transcript(state, version);
            return true;
        }
        transcript = default;
        return false;
    }

    public Transcript Take()
    {
        var state = State;
        var mailbox = state.Mailbox;
        if (mailbox == null || !mailbox.WaitForResult() || !mailbox.TryTake(out var version)) throw new InvalidOperationException("nothing was posted to this transcriber, or its transcript was already taken");
        return new Transcript(state, version);
    }

    static InvalidOperationException Running() => new("a posted transcription is still running on this transcriber; TryTake it first");
}

using System;
using System.Text;
using System.Threading;

namespace Needle;

internal sealed partial class AgentState
{
    public AgentMailbox? Mailbox;

    public AgentMailbox OpenMailbox()
    {
        if (Mailbox != null) return Mailbox;
        ThrowIfStreaming();
        OpenLog();
        return Mailbox = new AgentMailbox(this);
    }

    public void StopMailbox() => Mailbox?.Stop();
}

internal sealed class AgentMailbox
{
    const int Idle = 0, Queued = 1, Running = 2, Done = 3;

    readonly AgentState state;
    readonly Thread thread;
    readonly ManualResetEventSlim wake = new(false);
    readonly ManualResetEventSlim finished = new(true);
    int phase;
    int postedVersion;
    int length;
    bool toolResult;
    volatile bool stopping;
    volatile bool cancelQueued;

    public AgentMailbox(AgentState state)
    {
        this.state = state;
        thread = new Thread(Loop) { IsBackground = true, Name = "Needle agent" };
        thread.Start();
    }

    public bool Busy => Volatile.Read(ref phase) is Queued or Running;

    public int PostedVersion => Volatile.Read(ref postedVersion);

    public bool HasResult => Volatile.Read(ref phase) == Done && PostedVersion == state.Version;

    public bool TryPost(ReadOnlySpan<char> text, bool asToolResult)
    {
        if (Busy) return false;
        state.ThrowIfStreaming();
        var count = Encoding.UTF8.GetByteCount(text);
        if (count > state.Input.Length)
        {
            var log = PreparePost();
            state.Record(NeedleSession.FailedBeforeRun(FailureReason.InputTooLong), state.Calls);
            log.Finish(state.Kind);
            Volatile.Write(ref phase, Done);
            return true;
        }
        var written = count == 0 ? 0 : Encoding.UTF8.GetBytes(text, state.Input);
        return Enqueue(written, asToolResult);
    }

    public bool TryPost(ReadOnlySpan<byte> utf8, bool asToolResult)
    {
        if (Busy) return false;
        state.ThrowIfStreaming();
        if (utf8.Length > state.Input.Length)
        {
            var log = PreparePost();
            state.Record(NeedleSession.FailedBeforeRun(FailureReason.InputTooLong), state.Calls);
            log.Finish(state.Kind);
            Volatile.Write(ref phase, Done);
            return true;
        }
        utf8.CopyTo(state.Input);
        return Enqueue(utf8.Length, asToolResult);
    }

    public void Cancel() => cancelQueued = true;

    TurnLog PreparePost()
    {
        state.Invalidate();
        var log = state.Log!;
        log.Reset();
        Volatile.Write(ref postedVersion, state.Version);
        return log;
    }

    bool Enqueue(int bytes, bool asToolResult)
    {
        PreparePost();
        cancelQueued = false;
        length = bytes;
        toolResult = asToolResult;
        finished.Reset();
        Volatile.Write(ref phase, Queued);
        wake.Set();
        return true;
    }

    public bool TryTake(out int version)
    {
        version = 0;
        if (Volatile.Read(ref phase) != Done) return false;
        var posted = PostedVersion;
        Volatile.Write(ref phase, Idle);
        // A completed result belongs to the posting turn, not a later Ask,
        // Begin or Forget that may have superseded it.
        if (posted == 0 || posted != state.Version) return false;
        version = posted;
        return true;
    }

    public void WaitForResult() => finished.Wait();

    public void Stop()
    {
        if (stopping) return;
        stopping = true;
        state.Session.RequestCancel();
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
            Reply reply;
            var log = state.Log!;
            if (cancelQueued)
            {
                reply = new Reply(ReplyStatus.Cancelled, FailureReason.None, ReplyFlags.None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                state.Record(reply, state.Calls);
                log.Finish(state.Kind);
                Volatile.Write(ref phase, Done);
                finished.Set();
                continue;
            }
            try
            {
                var session = state.Session;
                if (session.BeginStreamed(new ReadOnlySpan<byte>(state.Input, 0, length), toolResult))
                    while (!session.StepStreamed(state.Calls, state.Reasoning, state.Response))
                    {
                        log.Observe(state);
                        log.Publish();
                    }
                log.Observe(state, final: true);
                reply = session.TurnResult;
            }
            catch
            {
                reply = NeedleSession.FailedBeforeRun(FailureReason.None);
            }
            state.Record(reply, state.Calls);
            log.Finish(state.Kind);
            Volatile.Write(ref phase, Done);
            finished.Set();
            if (stopping) return;
        }
    }
}

public readonly partial struct NeedleAgent
{
    public bool TryPost(string text) => State.OpenMailbox().TryPost((text ?? "").AsSpan(), false);

    public bool TryPost(ReadOnlySpan<char> text) => State.OpenMailbox().TryPost(text, false);

    public bool TryPost(ReadOnlySpan<byte> utf8) => State.OpenMailbox().TryPost(utf8, false);

    public void Post(string text)
    {
        if (!TryPost(text)) throw new InvalidOperationException("a posted request is still running on this agent; TryTake its answer first");
    }

    public void Post(ReadOnlySpan<char> text)
    {
        if (!TryPost(text)) throw new InvalidOperationException("a posted request is still running on this agent; TryTake its answer first");
    }

    public void Post(ReadOnlySpan<byte> utf8)
    {
        if (!TryPost(utf8)) throw new InvalidOperationException("a posted request is still running on this agent; TryTake its answer first");
    }

    public bool TryPostContinue(string resultJson) => State.OpenMailbox().TryPost((resultJson ?? "").AsSpan(), true);

    public bool TryPostContinue(ReadOnlySpan<byte> resultJsonUtf8) => State.OpenMailbox().TryPost(resultJsonUtf8, true);

    public bool IsBusy => State.Mailbox is { } mailbox && mailbox.Busy;

    public bool TryTake(out Answer answer)
    {
        var state = State;
        if (state.Mailbox is { } mailbox && mailbox.TryTake(out var version))
        {
            answer = new Answer(state, version);
            return true;
        }
        answer = default;
        return false;
    }

    public Answer Take()
    {
        var state = State;
        var mailbox = state.Mailbox ?? throw new InvalidOperationException("nothing was posted to this agent");
        mailbox.WaitForResult();
        if (!mailbox.TryTake(out var version)) throw new InvalidOperationException("nothing was posted to this agent, or its answer was already taken");
        return new Answer(state, version);
    }
}

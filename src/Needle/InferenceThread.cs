using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace Needle;

public sealed class InferenceThread : IDisposable
{
    readonly Queue<Action> queue = new();
    readonly Thread thread;
    bool closing;

    public InferenceThread(string name = "needle-inference")
    {
        thread = new Thread(Loop) { IsBackground = true, Name = name };
        thread.Start();
    }

    public Task<T> Run<T>(Func<T> work)
    {
        var completion = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        Enqueue(() =>
        {
            try { completion.SetResult(work()); }
            catch (Exception e) { completion.SetException(e); }
        });
        return completion.Task;
    }

    public Task Run(Action work) => Run(() => { work(); return 0; });

    void Enqueue(Action job)
    {
        lock (queue)
        {
            if (closing) throw new ObjectDisposedException(nameof(InferenceThread));
            queue.Enqueue(job);
            Monitor.Pulse(queue);
        }
    }

    void Loop()
    {
        for (;;)
        {
            Action job;
            lock (queue)
            {
                while (queue.Count == 0 && !closing) Monitor.Wait(queue);
                if (queue.Count == 0) return;
                job = queue.Dequeue();
            }
            job();
        }
    }

    public void Dispose()
    {
        lock (queue)
        {
            closing = true;
            Monitor.PulseAll(queue);
        }
        if (Thread.CurrentThread != thread) thread.Join();
    }
}

public sealed class NeedleService : IDisposable
{
    readonly InferenceThread thread = new();
    int disposed;
    Model? model;
    NeedleSession? session;

    public Task Start(string cactPath, string toolsJson, NeedleOptions? options = null) =>
        thread.Run(() =>
        {
            // Do not replace the working pair until the new session is ready.
            var nextModel = Model.Open(cactPath);
            NeedleSession nextSession;
            try { nextSession = new NeedleSession(nextModel, toolsJson, options); }
            catch
            {
                nextModel.Dispose();
                throw;
            }
            var previousSession = session;
            var previousModel = model;
            session = nextSession;
            model = nextModel;
            try { previousSession?.Dispose(); }
            finally { previousModel?.Dispose(); }
        });

    public Task<CallResult> Complete(string query) => thread.Run(() => Started.Complete(query));

    public Task<CallResult> CompleteWithToolResult(string resultJson) => thread.Run(() => Started.CompleteWithToolResult(resultJson));

    public Task Reset() => thread.Run(() => Started.Reset());

    NeedleSession Started => session ?? throw new InvalidOperationException("NeedleService.Start has not completed successfully");

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        try
        {
            thread.Run(() =>
            {
                session?.Dispose();
                model?.Dispose();
            }).Wait();
        }
        finally { thread.Dispose(); }
    }
}

public sealed class SpeechService : IDisposable
{
    readonly InferenceThread thread = new();
    int disposed;
    Model? model;
    Whistle? whistle;

    public Task Start(string cactPath, int threads = 1) =>
        thread.Run(() =>
        {
            var nextModel = Model.Open(cactPath);
            Whistle nextWhistle;
            try { nextWhistle = new Whistle(nextModel, threads); }
            catch
            {
                nextModel.Dispose();
                throw;
            }
            var previousWhistle = whistle;
            var previousModel = model;
            whistle = nextWhistle;
            model = nextModel;
            try { previousWhistle?.Dispose(); }
            finally { previousModel?.Dispose(); }
        });

    public Task<Transcription> Transcribe(float[] pcm, string? language = null, IReadOnlyList<string>? keywords = null, bool wordTimestamps = false) =>
        thread.Run(() => (whistle ?? throw new InvalidOperationException("SpeechService.Start has not completed successfully")).Transcribe(pcm, language, keywords, wordTimestamps));

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0) return;
        try
        {
            thread.Run(() =>
            {
                whistle?.Dispose();
                model?.Dispose();
            }).Wait();
        }
        finally { thread.Dispose(); }
    }
}

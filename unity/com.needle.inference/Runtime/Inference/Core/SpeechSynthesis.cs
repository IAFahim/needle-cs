using System;
using System.Threading;
using System.Runtime.ExceptionServices;

namespace Needle;

/// <summary>
/// A caller-supplied, already installed speech backend bound to one explicit
/// engine, locale and voice. No discovery, downloads or fallback are implied.
/// </summary>
public interface ISpeechBackend : IDisposable
{
    string EngineId { get; }
    string Locale { get; }
    string VoiceId { get; }
    int SampleRate { get; }

    /// <summary>
    /// Produce mono float PCM in synchronous, nonempty callbacks on the calling
    /// thread. Spans are valid only during each callback. Return the exact
    /// sample count. Cooperatively observe cancellation, propagate callback
    /// exceptions, and do not retain or invoke the sink after returning.
    /// </summary>
    int Synthesize(string text, AudioSink sink, CancellationToken cancellation);
}

/// <summary>
/// Call an explicitly selected external backend. The caller owns and disposes
/// the backend; this driver never loads a model, chooses a fallback or changes
/// the existing Chotu APIs. Concurrent use is governed by the backend.
/// </summary>
public static class SpeechSynthesis
{
    /// <summary>
    /// Stream one complete text request. The expected identifiers and sample
    /// rate must match the provider exactly. Optional finite-value validation
    /// scans every sample; otherwise PCM validity is the provider's contract.
    /// Cancellation or a fault can leave a caller with partial streamed output.
    /// </summary>
    public static int Stream(ISpeechBackend backend, string engineId, string locale, string voiceId,
        int sampleRate, string text, AudioSink sink, CancellationToken cancellation = default,
        bool validateFinitePcm = false)
    {
        if (backend == null) throw new ArgumentNullException(nameof(backend));
        if (sink == null) throw new ArgumentNullException(nameof(sink));
        return StreamCore(backend, engineId, locale, voiceId, sampleRate, text,
            new StreamConsumer(sink), out _, cancellation, validateFinitePcm);
    }

    interface IConsumer
    {
        void Consume(ReadOnlySpan<float> samples, int written, int end);
    }

    readonly struct StreamConsumer : IConsumer
    {
        readonly AudioSink sink;
        internal StreamConsumer(AudioSink sink) => this.sink = sink;
        public void Consume(ReadOnlySpan<float> samples, int written, int end) => sink(samples);
    }

    struct OwnedConsumer : IConsumer
    {
        internal float[] Pcm;

        public void Consume(ReadOnlySpan<float> samples, int written, int end)
        {
            if (end > Pcm.Length)
            {
                int growth = Pcm.Length <= int.MaxValue / 2 ? Math.Max(1024, Pcm.Length * 2) : end;
                Array.Resize(ref Pcm, Math.Max(end, growth));
            }
            samples.CopyTo(Pcm.AsSpan(written));
        }
    }

    static int StreamCore<TConsumer>(ISpeechBackend backend, string engineId, string locale, string voiceId,
        int sampleRate, string text, TConsumer consumer, out TConsumer result,
        CancellationToken cancellation, bool validateFinitePcm) where TConsumer : struct, IConsumer
    {
        if (string.IsNullOrWhiteSpace(engineId)) throw new ArgumentException("Expected engine identifier.", nameof(engineId));
        if (string.IsNullOrWhiteSpace(locale)) throw new ArgumentException("Expected locale identifier.", nameof(locale));
        if (string.IsNullOrWhiteSpace(voiceId)) throw new ArgumentException("Expected voice identifier.", nameof(voiceId));
        if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));
        if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("Expected nonempty text.", nameof(text));
        cancellation.ThrowIfCancellationRequested();
        if (!string.Equals(engineId, backend.EngineId, StringComparison.Ordinal) ||
            !string.Equals(locale, backend.Locale, StringComparison.Ordinal) ||
            !string.Equals(voiceId, backend.VoiceId, StringComparison.Ordinal) || sampleRate != backend.SampleRate)
            throw new ArgumentException("The selected speech backend identity or sample rate does not match.", nameof(backend));

        int written = 0;
        int thread = Environment.CurrentManagedThreadId;
        bool active = true, inCallback = false;
        ExceptionDispatchInfo? firstFailure = null;
        try
        {
            int reported;
            try
            {
                reported = backend.Synthesize(text, samples =>
                {
                    try
                    {
                        if (Environment.CurrentManagedThreadId != thread || !Volatile.Read(ref active))
                            throw new InvalidOperationException("Speech callbacks must be synchronous on the calling thread.");
                        Volatile.Read(ref firstFailure)?.Throw();
                        if (inCallback) throw new InvalidOperationException("A speech callback cannot reenter itself.");
                        inCallback = true;
                        try
                        {
                            cancellation.ThrowIfCancellationRequested();
                            if (samples.IsEmpty) throw new InvalidOperationException("Speech backend emitted an empty block.");
                            if (validateFinitePcm)
                                for (int i = 0; i < samples.Length; i++)
                                    if (float.IsNaN(samples[i]) || float.IsInfinity(samples[i]))
                                        throw new InvalidOperationException("Speech backend emitted non-finite PCM.");
                            int next = checked(written + samples.Length);
                            consumer.Consume(samples, written, next);
                            written = next;
                        }
                        finally { inCallback = false; }
                    }
                    catch (Exception e)
                    {
                        if (Volatile.Read(ref active))
                            Interlocked.CompareExchange(ref firstFailure, ExceptionDispatchInfo.Capture(e), null);
                        throw;
                    }
                }, cancellation);
            }
            catch
            {
                Volatile.Read(ref firstFailure)?.Throw();
                throw;
            }
            Volatile.Read(ref firstFailure)?.Throw();
            cancellation.ThrowIfCancellationRequested();
            if (reported <= 0 || reported != written)
                throw new InvalidOperationException("Speech backend reported an invalid sample count.");
            result = consumer;
            return written;
        }
        finally
        {
            Volatile.Write(ref active, false);
            consumer = default;
            Interlocked.Exchange(ref firstFailure, null);
        }
    }

    /// <summary>
    /// Collect an owned PCM array using the same explicit, cancellable stream.
    /// No partial array is returned after a cancellation or fault.
    /// </summary>
    public static float[] Speak(ISpeechBackend backend, string engineId, string locale, string voiceId,
        int sampleRate, string text, CancellationToken cancellation = default, bool validateFinitePcm = false)
    {
        if (backend == null) throw new ArgumentNullException(nameof(backend));
        int count = StreamCore(backend, engineId, locale, voiceId, sampleRate, text,
            new OwnedConsumer { Pcm = Array.Empty<float>() }, out var result, cancellation, validateFinitePcm);
        if (result.Pcm.Length != count) Array.Resize(ref result.Pcm, count);
        return result.Pcm;
    }
}

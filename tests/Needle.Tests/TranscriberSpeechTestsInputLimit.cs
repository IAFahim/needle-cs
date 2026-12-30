using System;
using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class TranscriberSpeechTestsInputLimit
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void NativeRateHonorsConfiguredMaximumAudioSeconds(bool explicitRate, bool forcedLanguage)
    {
        using var model = SpeechModel.Open(Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact"));
        using var ears = model.Transcriber(new TranscriberOptions { Threads = 1, BeamWidth = 1, MaxSeconds = 1 });

        var seconds = (Wav.SampleRate + 1) / (double)Wav.SampleRate;
        var microphone = new float[(Wav.SampleRate + 1) * 3];
        Assert.Equal(Wav.SampleRate + 1, Wav.ResampledLength(microphone.Length, 48000, Wav.SampleRate));
        var micRejected = forcedLanguage ? ears.Transcribe(microphone, 48000, "en"u8) : ears.Transcribe(microphone, 48000);
        AssertRejected(micRejected, seconds);

        var boundary = Native(ears, new float[Wav.SampleRate], explicitRate, forcedLanguage);
        Assert.Equal(TranscriptKind.Silence, boundary.Kind);
        Assert.Equal(TranscriptWhy.Silence, boundary.Why);
        Assert.Equal(1.0, boundary.AudioSeconds);
        Assert.True(boundary.Text.IsEmpty);

        var rejected = Native(ears, new float[Wav.SampleRate + 1], explicitRate, forcedLanguage);
        AssertRejected(rejected, seconds);

        Exception? stale = null;
        try { _ = boundary.Kind; }
        catch (Exception error) { stale = error; }
        Assert.IsType<InvalidOperationException>(stale);

        var next = Native(ears, new float[Wav.SampleRate], explicitRate, forcedLanguage);
        Assert.Equal(TranscriptKind.Silence, next.Kind);
        Assert.Equal(TranscriptWhy.Silence, next.Why);
    }

    [Fact]
    public void NativeAndResampledValidationKeepTheirExistingPrecedence()
    {
        using var model = SpeechModel.Open(Path.Combine(Assets.Root, "ref/hf/whistle/whistle.cact"));
        using var ears = model.Transcriber(new TranscriberOptions { Threads = 1, BeamWidth = 1, MaxSeconds = 1 });
        var native = new float[Wav.SampleRate + 1];
        var microphone = new float[native.Length * 3];

        Assert.Equal(TranscriptWhy.UnknownLanguage, ears.Transcribe(native, "xx"u8).Why);
        Assert.Equal(TranscriptWhy.UnknownLanguage, ears.Transcribe(native, Wav.SampleRate, "xx"u8).Why);
        Assert.Equal(TranscriptWhy.InputTooLong, ears.Transcribe(microphone, 48000, "xx"u8).Why);
        Assert.Equal(TranscriptWhy.BadSampleRate, ears.Transcribe(native, 999, "xx"u8).Why);
    }

    static Transcript Native(Transcriber ears, float[] pcm, bool explicitRate, bool forcedLanguage)
    {
        if (explicitRate)
            return forcedLanguage ? ears.Transcribe(pcm, Wav.SampleRate, "en"u8) : ears.Transcribe(pcm, Wav.SampleRate);
        return forcedLanguage ? ears.Transcribe(pcm, "en"u8) : ears.Transcribe(pcm);
    }

    static void AssertRejected(Transcript transcript, double seconds)
    {
        Assert.False(transcript.Ok);
        Assert.Equal(TranscriptKind.Failed, transcript.Kind);
        Assert.Equal(TranscriptWhy.InputTooLong, transcript.Why);
        Assert.Equal(seconds, transcript.AudioSeconds);
        Assert.True(transcript.Text.IsEmpty);
        Assert.True(transcript.Language.IsEmpty);
        Assert.Equal(0, transcript.Words.Count);
    }
}

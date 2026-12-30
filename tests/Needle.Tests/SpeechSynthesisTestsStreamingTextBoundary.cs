using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Xunit;

namespace Needle.Tests;

public sealed class SpeechSynthesisTestsStreamingTextBoundary
{
    static bool Same(float[] a, float[] b) =>
        MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));

    [Theory]
    [InlineData(1, 0)]
    [InlineData(1, 1)]
    [InlineData(8, 8)]
    public void CompletedClauseKeepsTextSeparatorAfterDrain(int chunk, int lookahead)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon)
        {
            ChunkSize = chunk,
            Lookahead = lookahead
        };
        const string first = "Hello world!";
        const string second = "How are you doing today?";
        string whole = first + " " + second;
        string left = tts.Phonemize(first);
        string right = tts.Phonemize(second);
        Assert.Equal(left + " " + right, tts.Phonemize(whole));
        Assert.Equal(right, tts.Phonemize(" " + second));
        var space = new List<int>();
        Assert.Equal(1, tts.Vocabulary.Encode(" ", space));
        Assert.Single(space);
        var voice = tts.Voice("af_heart", out var british);
        var expected = tts.Speak(whole, "af_heart");
        var omitted = tts.SpeakPhonemes(left + right, voice);
        Assert.False(Same(expected, omitted), "Omitting the separator must change the actual PCM.");
        var actual = new List<float>();
        using var stream = tts.Stream(voice, british);
        void Sink(ReadOnlySpan<float> samples) => actual.AddRange(samples.ToArray());
        stream.Push(first + " ", Sink);
        if (chunk == 1) Assert.True(stream.SamplesWritten > 0);
        stream.Push(second, Sink);
        stream.Finish(Sink);
        Assert.Equal((long)actual.Count, stream.SamplesWritten);
        var captured = actual.ToArray();
        Assert.True(Same(expected, captured),
            $"chunk={chunk}, lookahead={lookahead}, expected={expected.Length}, actual={captured.Length}, omitted={omitted.Length}, matches omitted separator={Same(omitted, captured)}");
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(1, 1)]
    public void SingleClauseMatchesOneShotAtLowLookahead(int chunk, int lookahead)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon)
        {
            ChunkSize = chunk,
            Lookahead = lookahead
        };
        const string text = "Hello world!";
        var expected = tts.Speak(text, "af_heart");
        var actual = new List<float>();
        using var stream = tts.Stream("af_heart");
        void Sink(ReadOnlySpan<float> samples) => actual.AddRange(samples.ToArray());
        stream.Push(text, Sink);
        stream.Finish(Sink);
        Assert.Equal((long)actual.Count, stream.SamplesWritten);
        Assert.True(Same(expected, actual.ToArray()));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void EmptyFragmentsDoNotCreateTextPrefixOrTrailingSpace(int lookahead)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon)
        {
            ChunkSize = 1,
            Lookahead = lookahead
        };
        const string text = "Hello world!";
        var expected = tts.Speak(text, "af_heart");
        var actual = new List<float>();
        using var stream = tts.Stream("af_heart");
        void Sink(ReadOnlySpan<float> samples) => actual.AddRange(samples.ToArray());
        stream.Push("", Sink);
        stream.Push(" \n ", Sink);
        stream.PushPhonemes(ReadOnlySpan<int>.Empty, Sink);
        stream.Push(text + " ", Sink);
        stream.Push("", Sink);
        stream.Push(" \n ", Sink);
        stream.Finish(Sink);
        Assert.Equal((long)actual.Count, stream.SamplesWritten);
        Assert.True(Same(expected, actual.ToArray()));
    }

    [Theory]
    [InlineData(1, 0, false)]
    [InlineData(1, 0, true)]
    [InlineData(1, 1, true)]
    [InlineData(8, 8, false)]
    public void RawPhonemeBoundaryBeforeTextUsesExactlyOneSeparator(int chunk, int lookahead, bool explicitSpace)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon)
        {
            ChunkSize = chunk,
            Lookahead = lookahead
        };
        const string first = "Hello world!";
        const string second = "How are you doing today?";
        string left = tts.Phonemize(first);
        string right = tts.Phonemize(second);
        var voice = tts.Voice("af_heart", out var british);
        var expected = tts.SpeakPhonemes(left + " " + right, voice);
        var raw = new List<int>();
        tts.Vocabulary.Encode(left + (explicitSpace ? " " : ""), raw);
        var actual = new List<float>();
        using var stream = tts.Stream(voice, british);
        void Sink(ReadOnlySpan<float> samples) => actual.AddRange(samples.ToArray());
        stream.PushPhonemes(raw.ToArray(), Sink);
        stream.PushPhonemes(ReadOnlySpan<int>.Empty, Sink);
        stream.Push(second, Sink);
        stream.Finish(Sink);
        Assert.Equal((long)actual.Count, stream.SamplesWritten);
        Assert.True(Same(expected, actual.ToArray()));
    }

    [Fact]
    public void RawPhonemePushesNeverInsertImplicitSeparator()
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon)
        {
            ChunkSize = 1,
            Lookahead = 0
        };
        string left = tts.Phonemize("Hello world!");
        string right = tts.Phonemize("How are you doing today?");
        var voice = tts.Voice("af_heart", out var british);
        var expected = tts.SpeakPhonemes(left + right, voice);
        var first = new List<int>();
        var second = new List<int>();
        tts.Vocabulary.Encode(left, first);
        tts.Vocabulary.Encode(right, second);
        var actual = new List<float>();
        using var stream = tts.Stream(voice, british);
        void Sink(ReadOnlySpan<float> samples) => actual.AddRange(samples.ToArray());
        stream.PushPhonemes(first.ToArray(), Sink);
        stream.PushPhonemes(ReadOnlySpan<int>.Empty, Sink);
        stream.PushPhonemes(second.ToArray(), Sink);
        stream.Finish(Sink);
        Assert.Equal((long)actual.Count, stream.SamplesWritten);
        Assert.True(Same(expected, actual.ToArray()));
    }
}

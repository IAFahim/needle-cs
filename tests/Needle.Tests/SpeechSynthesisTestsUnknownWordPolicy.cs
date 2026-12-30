using System;
using System.Collections.Generic;
using System.IO;
using Xunit;

namespace Needle.Tests;

public sealed class SpeechSynthesisTestsUnknownWordPolicy
{
    const string UnknownSentence = "Zxqvb is here.";
    const string KnownSentence = "Hello world!";

    static EnglishG2P Reference(bool british, UnknownWords policy)
    {
        var language = british ? "gb" : "us";
        return new EnglishG2P(Path.Combine(SpeechAssets.Lexicon, language + "_gold.json"),
            Path.Combine(SpeechAssets.Lexicon, language + "_silver.json"), british, policy);
    }

    [Theory]
    [InlineData(false, UnknownWords.Spell)]
    [InlineData(true, UnknownWords.Spell)]
    [InlineData(false, UnknownWords.Drop)]
    [InlineData(true, UnknownWords.Drop)]
    public void CachedPhonemizerFollowsPolicyChanges(bool british, UnknownWords initialPolicy)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon) { UnknownWords = initialPolicy };
        var initial = tts.G2P(british);
        var initialUnknown = initial.Phonemize(UnknownSentence);
        var initialKnown = initial.Phonemize(KnownSentence);
        Assert.Same(initial, tts.G2P(british));
        Assert.Equal(initialUnknown, tts.Phonemize(UnknownSentence, british));

        var nextPolicy = initialPolicy == UnknownWords.Spell ? UnknownWords.Drop : UnknownWords.Spell;
        var reference = Reference(british, nextPolicy);
        var nextUnknown = reference.Phonemize(UnknownSentence);
        Assert.NotEqual(initialUnknown, nextUnknown);
        Assert.Equal(initialKnown, reference.Phonemize(KnownSentence));

        tts.UnknownWords = nextPolicy;
        var changed = tts.G2P(british);
        Assert.Equal(nextUnknown, tts.Phonemize(UnknownSentence, british));
        Assert.Equal(nextUnknown, changed.Phonemize(UnknownSentence));
        Assert.Equal(initialKnown, changed.Phonemize(KnownSentence));
        Assert.Same(changed, tts.G2P(british));
        Assert.Equal(initialUnknown, initial.Phonemize(UnknownSentence));

        tts.UnknownWords = initialPolicy;
        Assert.Equal(initialUnknown, tts.Phonemize(UnknownSentence, british));
        Assert.Equal(initialKnown, tts.Phonemize(KnownSentence, british));
        Assert.Equal(nextUnknown, changed.Phonemize(UnknownSentence));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ExistingSpeechStreamRetainsItsPolicyAndNewStreamUsesChangedPolicy(bool british)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon);
        var spellPhonemes = tts.Phonemize(UnknownSentence, british);
        var dropPhonemes = Reference(british, UnknownWords.Drop).Phonemize(UnknownSentence);
        Assert.NotEqual(spellPhonemes, dropPhonemes);
        var voice = tts.Voice(british ? "bf_emma" : "af_heart", out var voiceBritish);
        Assert.Equal(british, voiceBritish);

        using var oldStream = tts.Stream(voice, british);
        tts.UnknownWords = UnknownWords.Drop;
        using var newStream = tts.Stream(voice, british);

        var spellExpected = tts.SpeakPhonemes(spellPhonemes, voice);
        var dropExpected = tts.SpeakPhonemes(dropPhonemes, voice);
        Assert.NotEmpty(spellExpected);
        Assert.NotEmpty(dropExpected);
        Assert.NotEqual(spellPhonemes, dropPhonemes);
        Assert.Equal(spellExpected, Drain(oldStream));
        Assert.Equal(dropExpected, Drain(newStream));
    }

    static float[] Drain(SpeakStream stream)
    {
        var output = new List<float>();
        void Sink(ReadOnlySpan<float> samples) => output.AddRange(samples.ToArray());
        stream.Push(UnknownSentence, Sink);
        stream.Finish(Sink);
        Assert.Equal((long)output.Count, stream.SamplesWritten);
        return output.ToArray();
    }
}

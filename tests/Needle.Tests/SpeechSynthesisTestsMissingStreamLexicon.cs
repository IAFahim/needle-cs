using System;
using System.IO;
using Xunit;

namespace Needle.Tests;

[Collection(nameof(SpeechTests))]
public sealed class SpeechSynthesisTestsMissingStreamLexicon
{
    const string KnownPhonemes = "həlˈO";

    [Fact]
    public void InvalidVoicePrecedesMissingLexicon()
    {
        var missing = MissingDirectory();
        using var tts = new TextToSpeech(SpeechAssets.Chotu, missing);
        var error = Assert.Throws<ArgumentException>(() =>
        {
            using var rejected = tts.Stream(Array.Empty<float>());
        });
        Assert.Equal($"a voice has {ChotuVoice.Dim} values, got 0", error.Message);
    }

    [Fact]
    public void InvalidTokenCapacityPrecedesInvalidVoiceAndMissingLexicon()
    {
        var missing = MissingDirectory();
        using var tts = new TextToSpeech(SpeechAssets.Chotu, missing) { ChunkSize = int.MaxValue, Lookahead = 1 };
        var error = Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            using var rejected = tts.Stream(Array.Empty<float>());
        });
        Assert.Equal("maxTokens", error.ParamName);
    }

    static string MissingDirectory()
    {
        var missing = Path.Combine(Path.GetTempPath(), "needle-missing-lexicon-" + Guid.NewGuid().ToString("N"));
        Assert.False(Directory.Exists(missing));
        Assert.False(File.Exists(missing));
        return missing;
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void MissingLexiconRejectsStreamBeforeNativeAllocationAndKeepsModel(bool british, bool namedVoice)
    {
        var missing = Path.Combine(Path.GetTempPath(), "needle-missing-lexicon-" + Guid.NewGuid().ToString("N"));
        Assert.False(Directory.Exists(missing));
        Assert.False(File.Exists(missing));

        using var tts = new TextToSpeech(SpeechAssets.Chotu, missing);
        var model = tts.Model;
        var voiceName = british ? "bf_emma" : "af_heart";
        var voice = tts.Voice(voiceName, out var voiceBritish);
        Assert.Equal(british, voiceBritish);
        var reference = tts.SpeakPhonemes(KnownPhonemes, voice);
        Assert.NotEmpty(reference);
        Assert.All(reference, sample => Assert.True(float.IsFinite(sample)));

        var beforeAllocations = Mem.Allocations;
        var beforeBytes = Mem.AllocatedBytes;
        var error = Assert.Throws<FileNotFoundException>(() =>
        {
            using var rejected = namedVoice ? tts.Stream(voiceName) : tts.Stream(voice, british);
        });
        var allocations = Mem.Allocations - beforeAllocations;
        var bytes = Mem.AllocatedBytes - beforeBytes;

        var locale = british ? "gb" : "us";
        Assert.Equal(Path.Combine(missing, locale + "_gold.json"), error.FileName);
        Assert.Same(model, tts.Model);
        Assert.Equal(reference, tts.SpeakPhonemes(KnownPhonemes, voice));
        if (Mem.CountersEnabled)
            Assert.True(allocations == 0 && bytes == 0, $"Missing lexicon allocated {allocations} native blocks ({bytes} requested bytes).");
    }
}

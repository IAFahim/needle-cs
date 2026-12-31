using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

public sealed class EnglishG2PLexiconCapacityTests
{
    readonly ITestOutputHelper output;
    public EnglishG2PLexiconCapacityTests(ITestOutputHelper output) => this.output = output;

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void SmallPublicDictionariesDoNotReserveLargeLexiconStorage(bool british, bool duplicate)
    {
        var dir = Path.Combine(Path.GetTempPath(), "needle-lexicon-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var gold = Path.Combine(dir, "gold.json");
            var silver = Path.Combine(dir, "silver.json");
            var finalGold = """{"cat":{"DEFAULT":"kæt","NOUN":"kæt","VERB":null}}""";
            var duplicateGold = """{"zebra":"zɛbɹə","cat":"bæt","cat":{"DEFAULT":"kæt","NOUN":"kæt","VERB":null}}""";
            var dog = british ? "dɒɡ" : "dɑɡ";
            File.WriteAllText(gold, duplicate ? duplicateGold : finalGold);
            File.WriteAllText(silver, "{\"dog\":\"" + dog + "\"}");
            var warm = new EnglishG2P(gold, silver, british, UnknownWords.Drop);
            Assert.Equal("kæt", warm.Phonemize("cat"));
            Assert.Equal(dog, warm.Phonemize("dog"));
            var before = GC.GetAllocatedBytesForCurrentThread();
            var actual = new EnglishG2P(gold, silver, british, UnknownWords.Drop);
            var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            Assert.Equal(british, actual.British);
            Assert.Equal("kæt", actual.Phonemize("cat"));
            Assert.Equal(dog, actual.Phonemize("dog"));
            Assert.Equal("kæt " + dog, actual.Phonemize("cat dog"));
            output.WriteLine("public constructor allocated bytes: {0}", allocated);
            Assert.InRange(allocated, 0, 1024 * 1024 - 1);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void EmptyInputAndEmptyDictionaryPreservePublicRecovery()
    {
        var dir = Path.Combine(Path.GetTempPath(), "needle-lexicon-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var gold = Path.Combine(dir, "gold.json");
            var silver = Path.Combine(dir, "silver.json");
            File.WriteAllText(gold, "");
            File.WriteAllText(silver, "{}");
            var error = Assert.Throws<InvalidDataException>(() => new EnglishG2P(gold, silver, false, UnknownWords.Drop));
            Assert.Equal("truncated lexicon JSON", error.Message);
            File.WriteAllText(gold, "{}");
            var empty = new EnglishG2P(gold, silver, false, UnknownWords.Drop);
            Assert.Equal("", empty.Phonemize("cat"));
            Assert.Equal(0, PronunciationLexicon.FromJson("{}").Count);
            File.WriteAllText(gold, """{"cat":"kæt"}""");
            Assert.Equal("kæt", new EnglishG2P(gold, silver, false, UnknownWords.Drop).Phonemize("cat"));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void DenseSortedDictionaryPreservesEveryExactAndAliasLookup()
    {
        const int rows = 4096;
        var json = new StringBuilder("{");
        for (var i = 0; i < rows; i++)
        {
            if (i != 0) json.Append(',');
            json.Append("\"w").Append(i.ToString("D4", CultureInfo.InvariantCulture)).Append("\":\"kæt\"");
        }
        json.Append('}');
        var input = json.ToString();
        var warm = PronunciationLexicon.FromJson("""{"cat":"kæt"}""");
        Assert.True(warm.TryGet("Cat", out _));
        var before = GC.GetAllocatedBytesForCurrentThread();
        var actual = PronunciationLexicon.FromJson(input);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(rows * 2, actual.Count);
        for (var i = 0; i < rows; i++)
        {
            var suffix = i.ToString("D4", CultureInfo.InvariantCulture);
            Assert.True(actual.TryGet("w" + suffix, out var pronunciation));
            Assert.Equal("kæt", pronunciation);
            Assert.True(actual.TryGet("W" + suffix, out pronunciation));
            Assert.Equal("kæt", pronunciation);
        }
        Assert.False(actual.TryGet("w4096", out _));
        output.WriteLine("dense lexicon allocated bytes: {0}; JSON chars: {1}", allocated, input.Length);
        Assert.InRange(allocated, 0, 2 * 1024 * 1024 - 1);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(32)]
    [InlineData(4096)]
    public void MinimalSizeDuplicateEntriesRetainLastOccurrence(int rows)
    {
        var json = "{" + string.Join(",", Enumerable.Repeat("\"\":\"\"", rows)) + "}";
        Assert.Equal(6 * rows + 1, json.Length);
        var actual = PronunciationLexicon.FromJson(json);
        Assert.Equal(1, actual.Count);
        Assert.True(actual.TryGet("", out var pronunciation));
        Assert.Equal("", pronunciation);
        var changed = json.Substring(0, json.Length - 2) + "last\"}";
        Assert.True(PronunciationLexicon.FromJson(changed).TryGet("", out pronunciation));
        Assert.Equal("last", pronunciation);
    }

    [Theory]
    [InlineData(1199999)]
    [InlineData(1200000)]
    [InlineData(1200001)]
    public void ExactCapacityBoundaryPreservesTaggedAndAliasLookup(int length)
    {
        const string dictionary = """{"cat":{"DEFAULT":"kæt","NOUN":"kæt","VERB":null}}""";
        var json = new string(' ', length - dictionary.Length) + dictionary;
        Assert.Equal(length, json.Length);
        var before = GC.GetAllocatedBytesForCurrentThread();
        var actual = PronunciationLexicon.FromJson(json);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(2, actual.Count);
        Assert.True(actual.TryGet("Cat", "NOUN", out var pronunciation));
        Assert.Equal("kæt", pronunciation);
        Assert.True(actual.TryGet("cat", "VERB", out pronunciation));
        Assert.Null(pronunciation);
        output.WriteLine("capacity boundary chars: {0}; allocated bytes: {1}", length, allocated);
    }
}

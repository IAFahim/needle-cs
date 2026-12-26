using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Xunit;

namespace Needle.Tests;

public sealed partial class EnglishG2PTests
{
    static readonly Lazy<EnglishG2P> Us = new(() => Load(false));
    static readonly Lazy<EnglishG2P> Gb = new(() => Load(true));

    static EnglishG2P Load(bool british)
    {
        var dir = SpeechAssets.Lexicon;
        var prefix = british ? "gb" : "us";
        if (!File.Exists(Path.Combine(dir, prefix + "_gold.json"))) throw new InvalidOperationException("missing ref/misaki; run tools/fetch.sh");
        return new EnglishG2P(Path.Combine(dir, prefix + "_gold.json"), Path.Combine(dir, prefix + "_silver.json"), british, UnknownWords.Drop);
    }

    static (int Lines, int Exact, double WordMatch) Compare(EnglishG2P g2p, string fixture)
    {
        var rows = File.ReadAllLines(Path.Combine(Assets.Root, "tests", "Needle.Tests", "Fixtures", fixture)).Select(l => l.Split('\t')).ToArray();
        int exact = 0, matched = 0, total = 0;
        foreach (var row in rows)
        {
            var output = g2p.Phonemize(row[0]);
            if (output == row[1]) exact++;
            var reference = row[1].Split(' ');
            total += reference.Length;
            var counts = new Dictionary<string, int>();
            foreach (var w in output.Split(' ')) counts[w] = counts.GetValueOrDefault(w) + 1;
            foreach (var w in reference)
                if (counts.GetValueOrDefault(w) > 0) { matched++; counts[w]--; }
        }
        return (rows.Length, exact, (double)matched / total);
    }

    [Theory]
    [InlineData(false, "g2p_us.tsv")]
    [InlineData(true, "g2p_gb.tsv")]
    public void MatchesTheReferencePhonemizer(bool british, string fixture)
    {
        var (lines, exact, words) = Compare(british ? Gb.Value : Us.Value, fixture);
        Assert.True(words >= 0.975, $"{fixture}: {words:P2} of words match");
        Assert.True(exact >= lines * 0.8, $"{fixture}: {exact}/{lines} lines match exactly");
    }

    [Theory]
    [InlineData("Hello world! How are you doing today?", "həlˈO wˈɜɹld! hˌW ɑɹ ju dˈuɪŋ tədˈA?")]
    [InlineData("She sells seashells by the seashore.", "ʃˌi sˈɛlz sˈiʃˌɛlz bI ðə sˈiʃˌɔɹ.")]
    public void PhonemizesCommonSentences(string text, string expected) => Assert.Equal(expected, Us.Value.Phonemize(text));

    [Fact]
    public void SpellsUnknownWordsByDefault()
    {
        var g2p = new EnglishG2P(Path.Combine(SpeechAssets.Lexicon, "us_gold.json"), Path.Combine(SpeechAssets.Lexicon, "us_silver.json"), false, UnknownWords.Spell);
        var dropped = Us.Value.Phonemize("Zxqvb is here.");
        var spelled = g2p.Phonemize("Zxqvb is here.");
        Assert.True(spelled.Length > dropped.Length, $"'{spelled}' should be longer than '{dropped}'");
    }

    [Theory]
    [InlineData(0, "zero")]
    [InlineData(15, "fifteen")]
    [InlineData(2345, "two thousand, three hundred and forty-five")]
    [InlineData(1000000, "one million")]
    public void CardinalNumbers(long value, string expected) => Assert.Equal(expected, NumberWords.Cardinal(value));

    [Theory]
    [InlineData(1999, "nineteen ninety-nine")]
    [InlineData(2005, "two thousand and five")]
    [InlineData(2024, "twenty twenty-four")]
    [InlineData(1900, "nineteen hundred")]
    public void Years(int value, string expected) => Assert.Equal(expected, NumberWords.Year(value));

    [Theory]
    [InlineData(1, "first")]
    [InlineData(22, "twenty-second")]
    [InlineData(100, "one hundredth")]
    public void Ordinals(long value, string expected) => Assert.Equal(expected, NumberWords.Ordinal(value));
}

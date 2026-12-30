using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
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
    [InlineData("us_gold.json", 178646, 3988894)]
    [InlineData("us_silver.json", 186722, 4153400)]
    [InlineData("gb_gold.json", 172932, 3800280)]
    [InlineData("gb_silver.json", 219532, 4965462)]
    public void SortedAsciiDictionariesRetainRawPackedPayload(string file, int logicalCount, int expectedBytes)
    {
        var lexicon = PronunciationLexicon.FromJsonFile(Path.Combine(SpeechAssets.Lexicon, file));
        Assert.Equal(logicalCount, lexicon.Count);
        int Bytes(string field)
        {
            var a = (Array)typeof(PronunciationLexicon).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(lexicon)!;
            return Buffer.ByteLength(a);
        }
        var payload = Bytes("keys") + Bytes("keyStarts") + Bytes("values") + Bytes("valueStarts");
        Assert.Equal(expectedBytes, payload);
        Assert.Equal(129 * sizeof(int), Bytes("firstStarts"));
    }

    static Dictionary<string, JsonElement> LegacyEntries(JsonElement root)
    {
        var expanded = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var pair in root.EnumerateObject())
        {
            var key = pair.Name;
            if (key.Length < 2) continue;
            var lower = key.ToLowerInvariant();
            var title = char.ToUpperInvariant(lower[0]) + lower.Substring(1).ToLowerInvariant();
            if (key == lower && key != title) expanded[title] = pair.Value;
            else if (key != lower && key == title) expanded[lower] = pair.Value;
        }
        foreach (var pair in root.EnumerateObject()) expanded[pair.Name] = pair.Value;
        return expanded;
    }

    static void RequireLookup(PronunciationLexicon actual, Dictionary<string, JsonElement> expected, string key)
    {
        var found = expected.TryGetValue(key, out var item);
        var tagged = found && item.ValueKind == JsonValueKind.Object;
        if (actual.Contains(key) != found || actual.IsTagged(key) != tagged)
            throw new InvalidOperationException($"presence/tagged mismatch at {key}");
        string? Value(JsonElement v) => v.ValueKind == JsonValueKind.Null ? null : v.GetString();
        string? defaultValue = found ? tagged ? item.TryGetProperty("DEFAULT", out var d) ? Value(d) : null : Value(item) : null;
        if (actual.TryGet(key, out var phonemes) != found || phonemes != defaultValue)
            throw new InvalidOperationException($"default pronunciation mismatch at {key}");
        const string missing = "__missing_tag__";
        if (actual.HasTag(key, missing) || actual.TryGet(key, missing, out phonemes) != found || phonemes != defaultValue)
            throw new InvalidOperationException($"missing tag fallback mismatch at {key}");
        if (!tagged) return;
        foreach (var prop in item.EnumerateObject())
            if (!actual.HasTag(key, prop.Name) || !actual.TryGet(key, prop.Name, out phonemes) || phonemes != Value(prop.Value))
                throw new InvalidOperationException($"explicit tag mismatch at {key}, {prop.Name}");
    }

    static void CompareAllQueries(PronunciationLexicon actual, JsonElement root)
    {
        var expected = LegacyEntries(root);
        Assert.Equal(expected.Count, actual.Count);
        foreach(var key in expected.Keys) RequireLookup(actual, expected, key);
        foreach(var raw in root.EnumerateObject())
        {
            var key = raw.Name;
            RequireLookup(actual, expected, key);
            RequireLookup(actual, expected, key.ToLowerInvariant());
            RequireLookup(actual, expected, key.ToUpperInvariant());
            if (key.Length > 0)
                RequireLookup(actual, expected, char.ToUpperInvariant(key[0]) + key.Substring(1).ToLowerInvariant());
            RequireLookup(actual, expected, key + "#");
            RequireLookup(actual, expected, "#" + key);
            RequireLookup(actual, expected, key + "A");
            RequireLookup(actual, expected, key + "\u00e9");
        }
        RequireLookup(actual, expected, "");
        RequireLookup(actual, expected, "x");
        RequireLookup(actual, expected, "\u00e9");
    }

    [Theory]
    [InlineData("us_gold.json")]
    [InlineData("us_silver.json")]
    [InlineData("gb_gold.json")]
    [InlineData("gb_silver.json")]
    public void StockLexiconMatchesIndependentLegacyExpansion(string file)
    {
        var json = File.ReadAllText(Path.Combine(SpeechAssets.Lexicon, file));
        using var doc = JsonDocument.Parse(json);
        CompareAllQueries(PronunciationLexicon.FromJson(json), doc.RootElement);
    }

    [Theory]
    [InlineData("""{"":"empty","ALL":"caps","Ab":"title","X":"one","a":"one","ab":"lower","abZ":"mixed","abc":{"DEFAULT":null,"NOUN":"noun"},"b\u0000":"nul","c-d":"hyphen","d9":"digit","e_":"underscore","z\u007f":"del"}""", true)]
    [InlineData("""{}""", true)]
    [InlineData("""{"a":"one"}""", true)]
    [InlineData("""{"z":"first","Ab":"title","ab":"later"}""", false)]
    [InlineData("""{"Ab":"first","\u0041b":"last","ab":"lower"}""", false)]
    [InlineData("""{"z":"first","Ab":"title","ab":"lower","Ab":"last","\u0041b":"escaped"}""", false)]
    [InlineData("""{"Ab":"ascii","École":"title","école":{"NOUN":null},"ωμέγα":"greek"}""", false)]
    public void CustomLexiconPreservesLegacyOrderingAndUnicode(string json, bool compact)
    {
        using var doc = JsonDocument.Parse(json);
        var actual = PronunciationLexicon.FromJson(json);
        CompareAllQueries(actual, doc.RootElement);
        var starts = (int[])typeof(PronunciationLexicon).GetField("keyStarts", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(actual)!;
        Assert.Equal(compact ? doc.RootElement.EnumerateObject().Count() : LegacyEntries(doc.RootElement).Count, starts.Length - 1);
        var first = (int[]?)typeof(PronunciationLexicon).GetField("firstStarts", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(actual);
        if (compact) Assert.Equal(129, first!.Length);
        else Assert.Null(first);
    }

    [Fact]
    public void CompactLexiconInitialIndexHandlesEveryAsciiBoundary()
    {
        var entries = new SortedDictionary<string, string>(StringComparer.Ordinal) { [""] = "empty" };
        for (int c = 0; c < 128; c++)
        {
            var first = ((char)c).ToString();
            entries[first] = c.ToString();
            entries[first + "a"] = "suffix" + c;
        }
        var json = JsonSerializer.Serialize(entries);
        using var doc = JsonDocument.Parse(json);
        var actual = PronunciationLexicon.FromJson(json);
        CompareAllQueries(actual, doc.RootElement);
        var expected = LegacyEntries(doc.RootElement);
        for (int c = 0; c < 256; c++)
        {
            string first = ((char)c).ToString();
            RequireLookup(actual, expected, first);
            RequireLookup(actual, expected, first + "a");
            RequireLookup(actual, expected, first + "b");
        }
        var starts = (int[])typeof(PronunciationLexicon).GetField("firstStarts", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(actual)!;
        for (int c = 0; c <= 128; c++) Assert.Equal(1 + 2 * c, starts[c]);
    }

    [Fact]
    public void CompactLexiconDoesNotTruncateLongAlias()
    {
        var word = new string('a', 1024);
        var json = JsonSerializer.Serialize(new Dictionary<string, string> { [word] = "long" });
        using var doc = JsonDocument.Parse(json);
        var actual = PronunciationLexicon.FromJson(json);
        CompareAllQueries(actual, doc.RootElement);
        Assert.True(actual.TryGet("A" + word.Substring(1), out var phonemes));
        Assert.Equal("long", phonemes);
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

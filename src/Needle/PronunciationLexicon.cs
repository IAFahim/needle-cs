using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace Needle;

internal sealed class PronunciationLexicon
{
    const char TaggedMark = '\u0001';
    const char NoneMark = '\u0002';

    readonly char[] keys;
    readonly int[] keyStarts;
    readonly char[] values;
    readonly int[] valueStarts;
    readonly bool asciiAliases;
    readonly int[]? firstStarts;
    readonly int count;

    public int Count => count;

    PronunciationLexicon(char[] keys, int[] keyStarts, char[] values, int[] valueStarts, bool asciiAliases)
    {
        this.keys = keys;
        this.keyStarts = keyStarts;
        this.values = values;
        this.valueStarts = valueStarts;
        this.asciiAliases = asciiAliases;
        count = keyStarts.Length - 1;
        if (asciiAliases)
        {
            var starts = new int[129];
            int row = 0, total = keyStarts.Length - 1;
            while (row < total && keyStarts[row] == keyStarts[row + 1]) row++;
            for (int c = 0; c < 128; c++)
            {
                starts[c] = row;
                while (row < total && keys[keyStarts[row]] == c) row++;
            }
            starts[128] = row;
            firstStarts = starts;
            for (int i = 0; i < keyStarts.Length - 1; i++)
            {
                var word = keys.AsSpan(keyStarts[i], keyStarts[i + 1] - keyStarts[i]);
                char other = AliasFirst(word);
                if (other != 0 && FindExact(word, other) < 0) count++;
            }
        }
    }

    public static PronunciationLexicon FromJsonFile(string path) => FromJson(File.ReadAllText(path, Encoding.UTF8));

    public static PronunciationLexicon FromJson(string json)
    {
        var raw = ParseEntries(json);
        if (IsSortedUniqueAscii(raw)) return Pack(raw, true);
        var grown = new Dictionary<string, string>(raw.Count * 2, StringComparer.Ordinal);
        foreach (var pair in raw)
        {
            var k = pair.Key;
            if (k.Length < 2) continue;
            var lower = k.ToLowerInvariant();
            if (k == lower)
            {
                var cap = Capitalize(k);
                if (k != cap) grown[cap] = pair.Value;
            }
            else if (k == Capitalize(lower)) grown[lower] = pair.Value;
        }
        foreach (var pair in raw) grown[pair.Key] = pair.Value;
        var ordered = new List<KeyValuePair<string, string>>(grown);
        ordered.Sort((a, b) => string.CompareOrdinal(a.Key, b.Key));
        return Pack(ordered, false);
    }

    static bool IsSortedUniqueAscii(List<KeyValuePair<string, string>> raw)
    {
        for (int i = 0; i < raw.Count; i++)
        {
            var key = raw[i].Key;
            for (int j = 0; j < key.Length; j++)
                if (key[j] > 127) return false;
            if (i > 0 && string.CompareOrdinal(raw[i - 1].Key, key) >= 0) return false;
        }
        return true;
    }

    static PronunciationLexicon Pack(List<KeyValuePair<string, string>> ordered, bool asciiAliases)
    {
        var keyLength = 0;
        var valueLength = 0;
        foreach (var pair in ordered)
        {
            keyLength += pair.Key.Length;
            valueLength += pair.Value.Length;
        }
        var keys = new char[keyLength];
        var values = new char[valueLength];
        var keyStarts = new int[ordered.Count + 1];
        var valueStarts = new int[ordered.Count + 1];
        int ka = 0, va = 0;
        for (var i = 0; i < ordered.Count; i++)
        {
            keyStarts[i] = ka;
            valueStarts[i] = va;
            ordered[i].Key.CopyTo(0, keys, ka, ordered[i].Key.Length);
            ordered[i].Value.CopyTo(0, values, va, ordered[i].Value.Length);
            ka += ordered[i].Key.Length;
            va += ordered[i].Value.Length;
        }
        keyStarts[ordered.Count] = ka;
        valueStarts[ordered.Count] = va;
        return new PronunciationLexicon(keys, keyStarts, values, valueStarts, asciiAliases);
    }

    internal static string Capitalize(string s)
    {
        if (s.Length == 0) return s;
        return char.ToUpperInvariant(s[0]) + s.Substring(1).ToLowerInvariant();
    }

    static char AliasFirst(ReadOnlySpan<char> word)
    {
        if (word.Length < 2) return '\0';
        char first = word[0], other;
        if (first >= 'a' && first <= 'z') other = (char)(first - ('a' - 'A'));
        else if (first >= 'A' && first <= 'Z') other = (char)(first + ('a' - 'A'));
        else return '\0';
        for (int i = 1; i < word.Length; i++)
            if (word[i] > 127 || (word[i] >= 'A' && word[i] <= 'Z')) return '\0';
        return other;
    }

    int FindExact(ReadOnlySpan<char> word, char overrideFirst = '\0')
    {
        int lo = 0, hi = keyStarts.Length - 2;
        if (firstStarts != null && word.Length != 0)
        {
            int initial = overrideFirst == 0 ? word[0] : overrideFirst;
            if (initial > 127) return -1;
            lo = firstStarts[initial];
            hi = firstStarts[initial + 1] - 1;
        }
        while (lo <= hi)
        {
            var mid = (lo + hi) >> 1;
            var key = new ReadOnlySpan<char>(keys, keyStarts[mid], keyStarts[mid + 1] - keyStarts[mid]);
            int c;
            if (overrideFirst == 0) c = key.SequenceCompareTo(word);
            else if (key.Length == 0) c = -1;
            else
            {
                c = key[0] - overrideFirst;
                if (c == 0) c = key.Slice(1).SequenceCompareTo(word.Slice(1));
            }
            if (c == 0) return mid;
            if (c < 0) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }

    int Find(ReadOnlySpan<char> word)
    {
        int exact = FindExact(word);
        if (exact >= 0 || !asciiAliases) return exact;
        char other = AliasFirst(word);
        return other == 0 ? -1 : FindExact(word, other);
    }

    public bool Contains(ReadOnlySpan<char> word) => Find(word) >= 0;

    ReadOnlySpan<char> Raw(int index) => new(values, valueStarts[index], valueStarts[index + 1] - valueStarts[index]);

    public bool IsTagged(ReadOnlySpan<char> word)
    {
        var i = Find(word);
        return i >= 0 && Raw(i).Length > 0 && Raw(i)[0] == TaggedMark;
    }

    public bool TryGet(ReadOnlySpan<char> word, out string? phonemes) => TryGet(word, "DEFAULT", out phonemes);

    public bool HasTag(ReadOnlySpan<char> word, string tag)
    {
        var i = Find(word);
        if (i < 0) return false;
        var raw = Raw(i);
        return raw.Length > 0 && raw[0] == TaggedMark && TaggedValue(raw, tag, out _);
    }

    public bool TryGet(ReadOnlySpan<char> word, string tag, out string? phonemes)
    {
        phonemes = null;
        var i = Find(word);
        if (i < 0) return false;
        var raw = Raw(i);
        if (raw.Length == 0 || raw[0] != TaggedMark)
        {
            phonemes = raw.ToString();
            return true;
        }
        if (!TaggedValue(raw, tag, out phonemes)) TaggedValue(raw, "DEFAULT", out phonemes);
        return true;
    }

    static bool TaggedValue(ReadOnlySpan<char> raw, string tag, out string? phonemes)
    {
        phonemes = null;
        var rest = raw.Slice(1);
        while (rest.Length > 0)
        {
            var end = rest.IndexOf(';');
            var item = end < 0 ? rest : rest.Slice(0, end);
            var eq = item.IndexOf('=');
            if (item.Slice(0, eq).SequenceEqual(tag.AsSpan()))
            {
                var v = item.Slice(eq + 1);
                phonemes = v.Length == 1 && v[0] == NoneMark ? null : v.ToString();
                return true;
            }
            if (end < 0) break;
            rest = rest.Slice(end + 1);
        }
        return false;
    }

    static List<KeyValuePair<string, string>> ParseEntries(string json)
    {
        var list = new List<KeyValuePair<string, string>>(Math.Min(200000, json.Length / 6));
        var sb = new StringBuilder(64);
        var at = 0;
        Skip(json, ref at);
        Expect(json, ref at, '{');
        Skip(json, ref at);
        if (Peek(json, at) == '}') return list;
        while (true)
        {
            Skip(json, ref at);
            var key = ReadString(json, ref at, sb);
            Skip(json, ref at);
            Expect(json, ref at, ':');
            Skip(json, ref at);
            if (Peek(json, at) == '"') list.Add(new KeyValuePair<string, string>(key, ReadString(json, ref at, sb)));
            else
            {
                Expect(json, ref at, '{');
                var tagged = new StringBuilder();
                tagged.Append(TaggedMark);
                var first = true;
                Skip(json, ref at);
                while (Peek(json, at) != '}')
                {
                    var tag = ReadString(json, ref at, sb);
                    Skip(json, ref at);
                    Expect(json, ref at, ':');
                    Skip(json, ref at);
                    if (!first) tagged.Append(';');
                    tagged.Append(tag).Append('=');
                    if (Peek(json, at) == '"') tagged.Append(ReadString(json, ref at, sb));
                    else
                    {
                        if (string.CompareOrdinal(json, at, "null", 0, 4) != 0) throw new InvalidDataException($"lexicon entry {key} has a value that is not a string or null");
                        at += 4;
                        tagged.Append(NoneMark);
                    }
                    first = false;
                    Skip(json, ref at);
                    if (Peek(json, at) == ',') at++;
                    Skip(json, ref at);
                }
                at++;
                list.Add(new KeyValuePair<string, string>(key, tagged.ToString()));
            }
            Skip(json, ref at);
            var c = Peek(json, at);
            at++;
            if (c == '}') break;
            if (c != ',') throw new InvalidDataException($"bad lexicon JSON near offset {at}");
        }
        return list;
    }

    static char Peek(string s, int at) => at < s.Length ? s[at] : throw new InvalidDataException("truncated lexicon JSON");

    static void Skip(string s, ref int at)
    {
        while (at < s.Length && (s[at] == ' ' || s[at] == '\n' || s[at] == '\r' || s[at] == '\t')) at++;
    }

    static void Expect(string s, ref int at, char c)
    {
        if (Peek(s, at) != c) throw new InvalidDataException($"expected '{c}' in lexicon JSON at offset {at}");
        at++;
    }

    static string ReadString(string s, ref int at, StringBuilder sb)
    {
        Expect(s, ref at, '"');
        var start = at;
        while (at < s.Length && s[at] != '"' && s[at] != '\\') at++;
        if (Peek(s, at) == '"')
        {
            var plain = s.Substring(start, at - start);
            at++;
            return plain;
        }
        sb.Clear();
        sb.Append(s, start, at - start);
        while (true)
        {
            var c = Peek(s, at++);
            if (c == '"') return sb.ToString();
            if (c != '\\')
            {
                sb.Append(c);
                continue;
            }
            var e = Peek(s, at++);
            switch (e)
            {
                case 'n': sb.Append('\n'); break;
                case 't': sb.Append('\t'); break;
                case 'r': sb.Append('\r'); break;
                case 'b': sb.Append('\b'); break;
                case 'f': sb.Append('\f'); break;
                case 'u':
                    sb.Append((char)int.Parse(s.Substring(at, 4), System.Globalization.NumberStyles.HexNumber, System.Globalization.CultureInfo.InvariantCulture));
                    at += 4;
                    break;
                default: sb.Append(e); break;
            }
        }
    }
}

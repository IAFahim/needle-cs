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

    public int Count => keyStarts.Length - 1;

    PronunciationLexicon(char[] keys, int[] keyStarts, char[] values, int[] valueStarts)
    {
        this.keys = keys;
        this.keyStarts = keyStarts;
        this.values = values;
        this.valueStarts = valueStarts;
    }

    public static PronunciationLexicon FromJsonFile(string path) => FromJson(File.ReadAllText(path, Encoding.UTF8));

    public static PronunciationLexicon FromJson(string json)
    {
        var raw = ParseEntries(json);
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
        return new PronunciationLexicon(keys, keyStarts, values, valueStarts);
    }

    internal static string Capitalize(string s)
    {
        if (s.Length == 0) return s;
        return char.ToUpperInvariant(s[0]) + s.Substring(1).ToLowerInvariant();
    }

    int Find(ReadOnlySpan<char> word)
    {
        int lo = 0, hi = Count - 1;
        while (lo <= hi)
        {
            var mid = (lo + hi) >> 1;
            var key = new ReadOnlySpan<char>(keys, keyStarts[mid], keyStarts[mid + 1] - keyStarts[mid]);
            var c = key.SequenceCompareTo(word);
            if (c == 0) return mid;
            if (c < 0) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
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
        var root = JsonValue.Parse(json.AsSpan());
        if (root.Kind != JsonKind.Object) throw new InvalidDataException("lexicon must be a JSON object");
        var list = new List<KeyValuePair<string, string>>(root.Members.Count);
        var sb = new StringBuilder();
        foreach (var member in root.Members)
        {
            var v = member.Value;
            if (v.Kind == JsonKind.String)
            {
                list.Add(new KeyValuePair<string, string>(member.Key, v.Text));
                continue;
            }
            if (v.Kind != JsonKind.Object) throw new InvalidDataException($"lexicon entry {member.Key} is not a string or object");
            sb.Clear();
            sb.Append(TaggedMark);
            var first = true;
            foreach (var tagged in v.Members)
            {
                if (!first) sb.Append(';');
                sb.Append(tagged.Key).Append('=');
                if (tagged.Value.Kind == JsonKind.String) sb.Append(tagged.Value.Text);
                else sb.Append(NoneMark);
                first = false;
            }
            list.Add(new KeyValuePair<string, string>(member.Key, sb.ToString()));
        }
        return list;
    }
}

using System;
using System.Buffers.Text;
using System.Text;

namespace Needle;

internal static class JsonArgs
{
    public static bool TryFind(ReadOnlySpan<byte> json, ReadOnlySpan<byte> key, out ReadOnlySpan<byte> value, out bool isString)
        => TryFind(json, key, default, false, out value, out isString);

    public static bool TryFind(ReadOnlySpan<byte> json, ReadOnlySpan<char> key, out ReadOnlySpan<byte> value, out bool isString)
        => TryFind(json, default, key, true, out value, out isString);

    static bool TryFind(ReadOnlySpan<byte> json, ReadOnlySpan<byte> keyUtf8, ReadOnlySpan<char> keyChars, bool chars, out ReadOnlySpan<byte> value, out bool isString)
    {
        value = default;
        isString = false;
        var at = 0;
        SkipSpace(json, ref at);
        if (at >= json.Length || json[at] != (byte)'{') return false;
        at++;
        while (true)
        {
            SkipSpace(json, ref at);
            if (at >= json.Length || json[at] == (byte)'}') return false;
            if (json[at] == (byte)',') { at++; continue; }
            if (json[at] != (byte)'"') return false;
            var keyStart = at + 1;
            if (!SkipString(json, ref at)) return false;
            var name = json.Slice(keyStart, at - 1 - keyStart);
            SkipSpace(json, ref at);
            if (at >= json.Length || json[at] != (byte)':') return false;
            at++;
            SkipSpace(json, ref at);
            var valueStart = at;
            var str = at < json.Length && json[at] == (byte)'"';
            if (!SkipValue(json, ref at)) return false;
            var matched = name.IndexOf((byte)'\\') < 0
                ? (chars ? Utf8Compare.EqualsOrdinal(name, keyChars) : name.SequenceEqual(keyUtf8))
                : EscapedKeyMatches(name, keyUtf8, keyChars, chars);
            if (matched)
            {
                isString = str;
                value = str ? json.Slice(valueStart + 1, at - valueStart - 2) : json.Slice(valueStart, at - valueStart);
                return true;
            }
        }
    }

    static bool EscapedKeyMatches(ReadOnlySpan<byte> name, ReadOnlySpan<byte> keyUtf8, ReadOnlySpan<char> keyChars, bool chars)
    {
        Span<byte> decoded = stackalloc byte[4];
        Span<byte> expected = stackalloc byte[4];
        var at = 0;
        var pendingAt = 0;
        var pendingLength = 0;
        while (!name.IsEmpty)
        {
            var slash = name.IndexOf((byte)'\\');
            var literal = slash < 0 ? name : name[..slash];
            if (!MatchKeyBytes(literal, keyUtf8, keyChars, chars, ref at, expected, ref pendingAt, ref pendingLength)) return false;
            if (slash < 0) break;
            name = name[slash..];
            if (name.Length < 2) return false;
            var size = 2;
            var kind = name[1];
            if (kind == (byte)'u')
            {
                size = 6;
                if (name.Length < size || !Utf8Parser.TryParse(name.Slice(2, 4), out ushort high, out var used, 'x') || used != 4) return false;
                if (high >= 0xD800 && high <= 0xDBFF)
                {
                    if (name.Length < 12 || name[6] != (byte)'\\' || name[7] != (byte)'u' ||
                        !Utf8Parser.TryParse(name.Slice(8, 4), out ushort low, out used, 'x') || used != 4 || low < 0xDC00 || low > 0xDFFF) return false;
                    size = 12;
                }
                else if (high >= 0xDC00 && high <= 0xDFFF) return false;
            }
            else if (kind is not ((byte)'"' or (byte)'\\' or (byte)'/' or (byte)'b' or (byte)'f' or (byte)'n' or (byte)'r' or (byte)'t')) return false;
            if (!TryUnescape(name[..size], decoded, out var written) ||
                !MatchKeyBytes(decoded[..written], keyUtf8, keyChars, chars, ref at, expected, ref pendingAt, ref pendingLength)) return false;
            name = name[size..];
        }
        return chars ? at == keyChars.Length && pendingAt == pendingLength : at == keyUtf8.Length;
    }

    static bool MatchKeyBytes(ReadOnlySpan<byte> part, ReadOnlySpan<byte> keyUtf8, ReadOnlySpan<char> keyChars, bool chars,
        ref int at, Span<byte> expected, ref int pendingAt, ref int pendingLength)
    {
        if (!chars)
        {
            if (!keyUtf8[at..].StartsWith(part)) return false;
            at += part.Length;
            return true;
        }
        foreach (var b in part)
        {
            if (pendingAt == pendingLength)
            {
                if (at == keyChars.Length) return false;
                var units = char.IsHighSurrogate(keyChars[at]) && at + 1 < keyChars.Length && char.IsLowSurrogate(keyChars[at + 1]) ? 2 : 1;
                pendingLength = Encoding.UTF8.GetBytes(keyChars.Slice(at, units), expected);
                pendingAt = 0;
                at += units;
            }
            if (expected[pendingAt++] != b) return false;
        }
        return true;
    }

    static void SkipSpace(ReadOnlySpan<byte> json, ref int at)
    {
        while (at < json.Length && json[at] is (byte)' ' or (byte)'\n' or (byte)'\r' or (byte)'\t') at++;
    }

    static bool SkipString(ReadOnlySpan<byte> json, ref int at)
    {
        at++;
        while (at < json.Length)
        {
            var c = json[at++];
            if (c == (byte)'\\') at++;
            else if (c == (byte)'"') return true;
        }
        return false;
    }

    static bool SkipValue(ReadOnlySpan<byte> json, ref int at)
    {
        if (at >= json.Length) return false;
        var c = json[at];
        if (c == (byte)'"') return SkipString(json, ref at);
        if (c == (byte)'{' || c == (byte)'[')
        {
            var depth = 0;
            while (at < json.Length)
            {
                c = json[at];
                if (c == (byte)'"') { if (!SkipString(json, ref at)) return false; continue; }
                if (c == (byte)'{' || c == (byte)'[') depth++;
                else if (c == (byte)'}' || c == (byte)']')
                {
                    depth--;
                    if (depth == 0) { at++; return true; }
                }
                at++;
            }
            return false;
        }
        var start = at;
        while (at < json.Length && json[at] is not ((byte)',' or (byte)'}' or (byte)']' or (byte)' ' or (byte)'\n' or (byte)'\r' or (byte)'\t')) at++;
        return at > start;
    }

    public static bool TryUnescape(ReadOnlySpan<byte> escaped, Span<byte> destination, out int written) =>
        Unescape(escaped, destination, false, out written);

    public static void UnescapeTruncating(ReadOnlySpan<byte> escaped, Span<byte> destination, out int written)
    {
        if (Unescape(escaped, destination, true, out written)) return;
        var cut = written;
        while (cut > 0 && (destination[cut - 1] & 0xC0) == 0x80) cut--;
        if (cut > 0 && destination[cut - 1] >= 0xC0)
        {
            var lead = destination[cut - 1];
            var need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2;
            if (written - (cut - 1) < need) written = cut - 1;
        }
    }

    static bool Unescape(ReadOnlySpan<byte> escaped, Span<byte> destination, bool partial, out int written)
    {
        written = 0;
        for (var i = 0; i < escaped.Length; i++)
        {
            var c = escaped[i];
            if (c != (byte)'\\')
            {
                if (written >= destination.Length) return false;
                destination[written++] = c;
                continue;
            }
            if (++i >= escaped.Length) return false;
            c = escaped[i];
            if (c == (byte)'u')
            {
                if (i + 4 >= escaped.Length || !Utf8Parser.TryParse(escaped.Slice(i + 1, 4), out ushort unit, out var used, 'x') || used != 4) return false;
                i += 4;
                int code = unit;
                if (unit >= 0xD800 && unit <= 0xDBFF && i + 6 < escaped.Length && escaped[i + 1] == (byte)'\\' && escaped[i + 2] == (byte)'u'
                    && Utf8Parser.TryParse(escaped.Slice(i + 3, 4), out ushort low, out used, 'x') && used == 4 && low >= 0xDC00 && low <= 0xDFFF)
                {
                    code = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
                    i += 6;
                }
                if (!WriteCodePoint(code, destination, ref written)) return false;
                continue;
            }
            byte decoded = c switch
            {
                (byte)'n' => (byte)'\n',
                (byte)'t' => (byte)'\t',
                (byte)'r' => (byte)'\r',
                (byte)'b' => 8,
                (byte)'f' => 12,
                _ => c,
            };
            if (written >= destination.Length) return false;
            destination[written++] = decoded;
        }
        return true;
    }

    static bool WriteCodePoint(int code, Span<byte> destination, ref int written)
    {
        var needed = code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
        if (written + needed > destination.Length) return false;
        switch (needed)
        {
            case 1: destination[written++] = (byte)code; break;
            case 2:
                destination[written++] = (byte)(0xC0 | (code >> 6));
                destination[written++] = (byte)(0x80 | (code & 0x3F));
                break;
            case 3:
                destination[written++] = (byte)(0xE0 | (code >> 12));
                destination[written++] = (byte)(0x80 | ((code >> 6) & 0x3F));
                destination[written++] = (byte)(0x80 | (code & 0x3F));
                break;
            default:
                destination[written++] = (byte)(0xF0 | (code >> 18));
                destination[written++] = (byte)(0x80 | ((code >> 12) & 0x3F));
                destination[written++] = (byte)(0x80 | ((code >> 6) & 0x3F));
                destination[written++] = (byte)(0x80 | (code & 0x3F));
                break;
        }
        return true;
    }
}

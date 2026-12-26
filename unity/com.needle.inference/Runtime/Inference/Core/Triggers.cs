using System;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;

namespace Needle;

internal sealed class Triggers
{
    internal const RegexOptions Options = RegexOptions.IgnoreCase | RegexOptions.CultureInvariant;
    static readonly TimeSpan Timeout = TimeSpan.FromMilliseconds(50);

    readonly record struct Pattern(int Tool, TriggerNfa? Nfa, Regex? Fallback);

    readonly Pattern[] patterns;
    readonly char[] chars;
    readonly int[] scratch;

    Triggers(Pattern[] patterns, int maxInputBytes, int scratchLength)
    {
        this.patterns = patterns;
        chars = new char[maxInputBytes + 1];
        scratch = new int[scratchLength];
    }

    public static Triggers? Compile(ToolSet set, string rawToolsJson, int maxInputBytes)
    {
        var raw = RepairPlan.RawTriggers(rawToolsJson);
        if (raw.Count == 0) return null;
        var patterns = new List<Pattern>();
        var characterSets = new TriggerNfa.CharacterSets();
        var scratchLength = 0;
        for (var t = 0; t < set.Tools.Count && t < 64; t++)
        {
            var original = set.OriginalName(set.Tools[t].GetString("name") ?? "");
            if (!raw.TryGetValue(original, out var list)) continue;
            foreach (var text in list)
            {
                Regex regex;
                try { regex = new Regex(text, Options, Timeout); }
                catch (ArgumentException) { continue; }
                var nfa = TriggerNfa.TryCompile(text, characterSets);
                if (nfa != null) scratchLength = Math.Max(scratchLength, nfa.ScratchLength);
                patterns.Add(new Pattern(t, nfa, nfa == null ? regex : null));
            }
        }
        return patterns.Count == 0 ? null : new Triggers(patterns.ToArray(), maxInputBytes, scratchLength);
    }

    public ulong Match(ReadOnlySpan<byte> request)
    {
        if (request.Length >= chars.Length) request = request[..(chars.Length - 1)];
        var length = Encoding.UTF8.GetChars(request, chars);
        var text = chars.AsSpan(0, length);
#if NETSTANDARD2_1
        string? fallbackText = null;
#endif
        var mask = 0UL;
        foreach (var pattern in patterns)
        {
            var bit = 1UL << pattern.Tool;
            if ((mask & bit) != 0) continue;
            if (pattern.Nfa is { } nfa)
            {
                if (nfa.IsMatch(text, scratch)) mask |= bit;
                continue;
            }
            try
            {
#if NETSTANDARD2_1
                fallbackText ??= new string(text);
                if (pattern.Fallback!.IsMatch(fallbackText)) mask |= bit;
#else
                if (pattern.Fallback!.IsMatch(text)) mask |= bit;
#endif
            }
            catch (RegexMatchTimeoutException) { }
        }
        return mask;
    }
}

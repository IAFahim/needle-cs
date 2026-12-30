using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

using NoAutoStaticsCleanup = Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanupAttribute;

namespace Needle
{

public enum UnknownWords : byte
{
    Spell,
    Drop,
}

public sealed class EnglishG2P
{
    const char Primary = 'ˈ';
    const char Secondary = 'ˌ';
    const string Stresses = "ˌˈ";
    const string Diphthongs = "AIOQWYʤʧ";
    const string Vowels = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
    const string Consonants = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
    const string UsTaus = "AIOWYiuæɑəɛɪɹʊʌ";
    const string SubtokenJunks = "',-._‘’/";
    const string Puncts = ";:,.!?—…\"“”";
    const string NonQuotePuncts = ";:,.!?—…";

    static readonly Regex Subtoken = new(
        @"^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$",
        RegexOptions.CultureInvariant);

    static readonly Regex DoubledIng = new(@"([bcdgklmnprstvxz])\1ing$|cking$", RegexOptions.CultureInvariant);
    static readonly Regex NumberSuffix = new(@"[a-z']+$", RegexOptions.CultureInvariant);

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly Dictionary<string, (string Unit, string Sub)> Currencies = new()
    {
        ["$"] = ("dollar", "cent"),
        ["£"] = ("pound", "pence"),
        ["€"] = ("euro", "cent"),
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly Dictionary<string, string> Symbols = new() { ["%"] = "percent", ["&"] = "and", ["+"] = "plus", ["@"] = "at" };
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly Dictionary<string, string> AddSymbols = new() { ["."] = "dot", ["/"] = "slash" };
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> PunctTags = new() { ".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP" };
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly Dictionary<string, string> PunctTagPhonemes = new() { ["-LRB-"] = "(", ["-RRB-"] = ")", ["``"] = "“", ["\"\""] = "”", ["''"] = "”" };
    static readonly string[] Ordinals = { "st", "nd", "rd", "th" };

    readonly PronunciationLexicon golds;
    readonly PronunciationLexicon silvers;
    readonly bool british;
    readonly UnknownWords unknown;

    public bool British => british;

    internal EnglishG2P WithUnknownWords(UnknownWords value) =>
        value == unknown ? this : new EnglishG2P(golds, silvers, british, value);

    public EnglishG2P(string goldJsonPath, string silverJsonPath, bool british = false, UnknownWords unknown = UnknownWords.Spell)
        : this(PronunciationLexicon.FromJsonFile(goldJsonPath), PronunciationLexicon.FromJsonFile(silverJsonPath), british, unknown)
    {
    }

    internal EnglishG2P(PronunciationLexicon golds, PronunciationLexicon silvers, bool british, UnknownWords unknown)
    {
        this.golds = golds;
        this.silvers = silvers;
        this.british = british;
        this.unknown = unknown;
    }

    sealed class Tok
    {
        public string Text = "";
        public string Tag = "";
        public string Whitespace = "";
        public bool IsHead = true;
        public string? Alias;
        public string? Phonemes;
        public double? Stress;
        public string? Currency;
        public string NumFlags = "";
        public bool Prespace;
        public int? Rating;

        public Tok Copy() => (Tok)MemberwiseClone();

        public bool IsTo() => Text is "to" or "To" || (Text == "TO" && Tag is "TO" or "IN");

        public int StressWeight()
        {
            if (string.IsNullOrEmpty(Phonemes)) return 0;
            var w = 0;
            foreach (var c in Phonemes!) w += Diphthongs.IndexOf(c) >= 0 ? 2 : 1;
            return w;
        }
    }

    struct Context
    {
        public bool? FutureVowel;
        public bool FutureTo;
    }

    public string Phonemize(string text)
    {
        var tokens = Tokenize(text);
        var words = Retokenize(tokens);
        var ctx = new Context();
        for (var i = words.Count - 1; i >= 0; i--)
        {
            var group = words[i];
            if (group.Count == 1)
            {
                var w = group[0];
                if (w.Phonemes == null) (w.Phonemes, w.Rating) = Word(w.Copy(), ctx);
                if (w.Phonemes == null && unknown == UnknownWords.Spell) (w.Phonemes, w.Rating) = Spell(w.Alias ?? w.Text);
                ctx = TokenContext(ctx, w.Phonemes, w);
                continue;
            }
            int left = 0, right = group.Count;
            var spell = false;
            while (left < right)
            {
                Tok? t = null;
                var anySet = false;
                for (var k = left; k < right; k++) anySet |= group[k].Alias != null || group[k].Phonemes != null;
                if (!anySet) t = Merge(group, left, right, null);
                var (ps, rating) = t == null ? (null, null) : Word(t, ctx);
                if (ps != null)
                {
                    group[left].Phonemes = ps;
                    group[left].Rating = rating;
                    for (var k = left + 1; k < right; k++)
                    {
                        group[k].Phonemes = "";
                        group[k].Rating = rating;
                    }
                    ctx = TokenContext(ctx, ps, t!);
                    right = left;
                    left = 0;
                }
                else if (left + 1 < right) left++;
                else
                {
                    right--;
                    var last = group[right];
                    if (last.Phonemes == null)
                    {
                        if (AllIn(last.Text, SubtokenJunks))
                        {
                            last.Phonemes = "";
                            last.Rating = 3;
                        }
                        else if (unknown == UnknownWords.Spell) spell = true;
                    }
                    left = 0;
                }
            }
            if (spell)
            {
                foreach (var t in group)
                    if (t.Phonemes == null)
                    {
                        var (ps, r) = Spell(t.Text);
                        t.Phonemes = ps;
                        t.Rating = r;
                    }
            }
            ResolveTokens(group);
        }
        var result = new StringBuilder();
        foreach (var group in words)
        {
            var merged = group.Count == 1 ? group[0] : Merge(group, 0, group.Count, "");
            result.Append(merged.Phonemes ?? "").Append(merged.Whitespace);
        }
        result.Replace('ɾ', 'T').Replace('ʔ', 't');
        return result.ToString();
    }

    (string?, int?) Spell(string word)
    {
        var parts = new StringBuilder();
        foreach (var c in word)
        {
            if (!char.IsLetter(c)) continue;
            var letter = char.ToUpperInvariant(c).ToString();
            if (!golds.TryGet(letter.AsSpan(), out var p) || p == null) continue;
            parts.Append(p);
        }
        if (parts.Length == 0) return (null, null);
        var ps = ApplyStress(parts.ToString(), 0);
        var cut = ps!.LastIndexOf(Secondary);
        if (cut >= 0) ps = ps.Substring(0, cut) + Primary + ps.Substring(cut + 1);
        return (ps, 1);
    }

    static bool AllIn(string text, string set)
    {
        foreach (var c in text) if (set.IndexOf(c) < 0) return false;
        return true;
    }

    static bool IsUpper(string s) => s == s.ToUpperInvariant();
    static bool IsLower(string s) => s == s.ToLowerInvariant();

    static bool IsAlpha(string s)
    {
        if (s.Length == 0) return false;
        foreach (var c in s) if (!char.IsLetter(c)) return false;
        return true;
    }

    static bool IsAsciiDigits(string s)
    {
        if (s.Length == 0) return false;
        foreach (var c in s) if (c < '0' || c > '9') return false;
        return true;
    }

    static bool LexiconOrd(char c) => c == '\'' || c == '-' || c is >= 'A' and <= 'Z' || c is >= 'a' and <= 'z';

    static Tok Merge(List<Tok> tokens, int from, int to, string? unk)
    {
        var text = new StringBuilder();
        for (var k = from; k < to - 1; k++) text.Append(tokens[k].Text).Append(tokens[k].Whitespace);
        text.Append(tokens[to - 1].Text);
        string? phonemes = null;
        if (unk != null)
        {
            var sb = new StringBuilder();
            for (var k = from; k < to; k++)
            {
                var t = tokens[k];
                if (t.Prespace && sb.Length > 0 && !char.IsWhiteSpace(sb[sb.Length - 1]) && !string.IsNullOrEmpty(t.Phonemes)) sb.Append(' ');
                sb.Append(t.Phonemes ?? unk);
            }
            phonemes = sb.ToString();
        }
        Tok best = tokens[from];
        var bestScore = -1;
        double? stress = null;
        var stressCount = 0;
        string? currency = null;
        var flags = new SortedSet<char>();
        int? rating = int.MaxValue;
        for (var k = from; k < to; k++)
        {
            var t = tokens[k];
            var score = 0;
            foreach (var c in t.Text) score += char.ToLowerInvariant(c) == c ? 1 : 2;
            if (score > bestScore)
            {
                bestScore = score;
                best = t;
            }
            if (t.Stress != null && t.Stress != stress)
            {
                stress = t.Stress;
                stressCount++;
            }
            if (t.Currency != null && (currency == null || string.CompareOrdinal(t.Currency, currency) > 0)) currency = t.Currency;
            foreach (var c in t.NumFlags) flags.Add(c);
            rating = rating == null || t.Rating == null ? null : Math.Min(rating.Value, t.Rating.Value);
        }
        return new Tok
        {
            Text = text.ToString(),
            Tag = best.Tag,
            Whitespace = tokens[to - 1].Whitespace,
            IsHead = tokens[from].IsHead,
            Phonemes = phonemes,
            Stress = stressCount == 1 ? stress : null,
            Currency = currency,
            NumFlags = new string(flags.ToArray()),
            Prespace = tokens[from].Prespace,
            Rating = rating,
        };
    }

    static string? ApplyStress(string? ps, double? stress)
    {
        if (ps == null || stress == null) return ps;
        var s = stress.Value;
        bool HasAny()
        {
            foreach (var c in ps) if (c == Primary || c == Secondary) return true;
            return false;
        }
        bool HasVowel()
        {
            foreach (var c in ps) if (Vowels.IndexOf(c) >= 0) return true;
            return false;
        }
        if (s < -1) return ps.Replace(Primary.ToString(), "").Replace(Secondary.ToString(), "");
        if (s == -1 || ((s == 0 || s == -0.5) && ps.IndexOf(Primary) >= 0))
            return ps.Replace(Secondary.ToString(), "").Replace(Primary, Secondary);
        if ((s == 0 || s == 0.5 || s == 1) && !HasAny())
            return HasVowel() ? Restress(Secondary + ps) : ps;
        if (s >= 1 && ps.IndexOf(Primary) < 0 && ps.IndexOf(Secondary) >= 0)
            return ps.Replace(Secondary, Primary);
        if (s > 1 && !HasAny())
            return HasVowel() ? Restress(Primary + ps) : ps;
        return ps;
    }

    static string Restress(string ps)
    {
        var keyed = new List<(double Key, char C)>(ps.Length);
        for (var i = 0; i < ps.Length; i++) keyed.Add((i, ps[i]));
        for (var i = 0; i < ps.Length; i++)
        {
            if (Stresses.IndexOf(ps[i]) < 0) continue;
            var j = i;
            while (j < ps.Length && Vowels.IndexOf(ps[j]) < 0) j++;
            if (j == ps.Length) throw new InvalidOperationException("stress without a vowel");
            keyed[i] = (j - 0.5, ps[i]);
        }
        var ordered = keyed.Select((x, idx) => (x.Key, idx, x.C)).OrderBy(x => x.Key).ThenBy(x => x.C).ThenBy(x => x.idx);
        var sb = new StringBuilder(ps.Length);
        foreach (var x in ordered) sb.Append(x.C);
        return sb.ToString();
    }

    (string?, int?) NNP(string word)
    {
        var sb = new StringBuilder();
        foreach (var c in word)
        {
            if (!char.IsLetter(c)) continue;
            if (!golds.TryGet(char.ToUpperInvariant(c).ToString().AsSpan(), out var p) || p == null) return (null, null);
            sb.Append(p);
        }
        var ps = ApplyStress(sb.ToString(), 0)!;
        var cut = ps.LastIndexOf(Secondary);
        if (cut >= 0) ps = ps.Substring(0, cut) + Primary + ps.Substring(cut + 1);
        return (ps, 3);
    }

    static string? ParentTag(string? tag)
    {
        if (tag == null) return null;
        if (tag.StartsWith("VB", StringComparison.Ordinal)) return "VERB";
        if (tag.StartsWith("NN", StringComparison.Ordinal)) return "NOUN";
        if (tag.StartsWith("ADV", StringComparison.Ordinal) || tag.StartsWith("RB", StringComparison.Ordinal)) return "ADV";
        if (tag.StartsWith("ADJ", StringComparison.Ordinal) || tag.StartsWith("JJ", StringComparison.Ordinal)) return "ADJ";
        return tag;
    }

    string Gold(string word, string tag = "DEFAULT")
    {
        golds.TryGet(word.AsSpan(), tag, out var p);
        return p!;
    }

    (string?, int?) SpecialCase(string word, string tag, double? stress, Context ctx)
    {
        if (tag == "ADD" && AddSymbols.TryGetValue(word, out var add)) return Lookup(add, null, -0.5, ctx);
        if (Symbols.TryGetValue(word, out var sym)) return Lookup(sym, null, null, ctx);
        var stripped = word.Trim('.');
        if (stripped.Contains('.') && IsAlpha(word.Replace(".", "")) && word.Split('.').Max(p => p.Length) < 3) return NNP(word);
        if (word is "a" or "A") return (tag == "DT" ? "ɐ" : "ˈA", 4);
        if (word is "am" or "Am" or "AM")
        {
            if (tag.StartsWith("NN", StringComparison.Ordinal)) return NNP(word);
            if (ctx.FutureVowel == null || word != "am" || (stress != null && stress > 0)) return (Gold("am"), 4);
            return ("ɐm", 4);
        }
        if (word is "an" or "An" or "AN")
        {
            if (word == "AN" && tag.StartsWith("NN", StringComparison.Ordinal)) return NNP(word);
            return ("ɐn", 4);
        }
        if (word == "I" && tag == "PRP") return (Secondary + "I", 4);
        if (word is "by" or "By" or "BY" && ParentTag(tag) == "ADV") return ("bˈI", 4);
        if (word is "to" or "To" || (word == "TO" && tag is "TO" or "IN"))
            return (ctx.FutureVowel switch { null => Gold("to"), false => "tə", true => "tʊ" }, 4);
        if (word is "in" or "In" || (word == "IN" && tag != "NNP"))
            return ((ctx.FutureVowel == null || tag != "IN" ? Primary.ToString() : "") + "ɪn", 4);
        if (word is "the" or "The" || (word == "THE" && tag == "DT")) return (ctx.FutureVowel == true ? "ði" : "ðə", 4);
        if (tag == "IN" && Regex.IsMatch(word, @"^(?i)vs\.?$")) return Lookup("versus", null, null, ctx);
        if (word is "used" or "Used" or "USED")
        {
            if (tag is "VBD" or "JJ" && ctx.FutureTo) return (Gold("used", "VBD"), 4);
            return (Gold("used"), 4);
        }
        return (null, null);
    }

    bool IsKnown(string word, string? tag)
    {
        if (golds.Contains(word.AsSpan()) || Symbols.ContainsKey(word) || silvers.Contains(word.AsSpan())) return true;
        if (!IsAlpha(word) || !word.All(LexiconOrd)) return false;
        if (word.Length == 1) return true;
        if (IsUpper(word) && golds.Contains(word.ToLowerInvariant().AsSpan())) return true;
        var tail = word.Substring(1);
        return tail == tail.ToUpperInvariant();
    }

    (string?, int?) Lookup(string word, string? tag, double? stress, Context? ctx)
    {
        bool? isNNP = null;
        if (IsUpper(word) && !golds.Contains(word.AsSpan()))
        {
            word = word.ToLowerInvariant();
            isNNP = tag == "NNP";
        }
        string? ps = null;
        int rating = 4;
        var lexicon = golds;
        var found = golds.Contains(word.AsSpan());
        if (!found && isNNP != true)
        {
            lexicon = silvers;
            found = silvers.Contains(word.AsSpan());
            rating = 3;
        }
        if (found)
        {
            if (lexicon.IsTagged(word.AsSpan()))
            {
                string useTag;
                if (ctx != null && ctx.Value.FutureVowel == null && lexicon.HasTag(word.AsSpan(), "None")) useTag = "None";
                else if (tag != null && lexicon.HasTag(word.AsSpan(), tag)) useTag = tag;
                else useTag = ParentTag(tag) ?? "DEFAULT";
                lexicon.TryGet(word.AsSpan(), useTag, out ps);
            }
            else lexicon.TryGet(word.AsSpan(), out ps);
        }
        if (ps == null || (isNNP == true && ps.IndexOf(Primary) < 0))
        {
            var (nps, nr) = NNP(word);
            if (nps != null) return (nps, nr);
        }
        return (ApplyStress(ps, stress), ps == null ? null : rating);
    }

    string? S(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        var last = stem![stem.Length - 1];
        if ("ptkfθ".IndexOf(last) >= 0) return stem + "s";
        if ("szʃʒʧʤ".IndexOf(last) >= 0) return stem + (british ? "ɪ" : "ᵻ") + "z";
        return stem + "z";
    }

    (string?, int?) StemS(string word, string? tag, double? stress, Context? ctx)
    {
        if (word.Length < 3 || !word.EndsWith("s", StringComparison.Ordinal)) return (null, null);
        string stem;
        if (!word.EndsWith("ss", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 1), tag)) stem = word.Substring(0, word.Length - 1);
        else if ((word.EndsWith("'s", StringComparison.Ordinal) || (word.Length > 4 && word.EndsWith("es", StringComparison.Ordinal) && !word.EndsWith("ies", StringComparison.Ordinal))) && IsKnown(word.Substring(0, word.Length - 2), tag))
            stem = word.Substring(0, word.Length - 2);
        else if (word.Length > 4 && word.EndsWith("ies", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 3) + "y", tag))
            stem = word.Substring(0, word.Length - 3) + "y";
        else return (null, null);
        var (ps, rating) = Lookup(stem, tag, stress, ctx);
        return (S(ps), rating);
    }

    string? Ed(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        var last = stem![stem.Length - 1];
        if ("pkfθʃsʧ".IndexOf(last) >= 0) return stem + "t";
        if (last == 'd') return stem + (british ? "ɪ" : "ᵻ") + "d";
        if (last != 't') return stem + "d";
        if (british || stem.Length < 2) return stem + "ɪd";
        if (UsTaus.IndexOf(stem[stem.Length - 2]) >= 0) return stem.Substring(0, stem.Length - 1) + "ɾᵻd";
        return stem + "ᵻd";
    }

    (string?, int?) StemEd(string word, string? tag, double? stress, Context? ctx)
    {
        if (word.Length < 4 || !word.EndsWith("d", StringComparison.Ordinal)) return (null, null);
        string stem;
        if (!word.EndsWith("dd", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 1), tag)) stem = word.Substring(0, word.Length - 1);
        else if (word.Length > 4 && word.EndsWith("ed", StringComparison.Ordinal) && !word.EndsWith("eed", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 2), tag))
            stem = word.Substring(0, word.Length - 2);
        else return (null, null);
        var (ps, rating) = Lookup(stem, tag, stress, ctx);
        return (Ed(ps), rating);
    }

    string? Ing(string? stem)
    {
        if (string.IsNullOrEmpty(stem)) return null;
        var last = stem![stem.Length - 1];
        if (british)
        {
            if (last is 'ə' or 'ː') return null;
        }
        else if (stem.Length > 1 && last == 't' && UsTaus.IndexOf(stem[stem.Length - 2]) >= 0) return stem.Substring(0, stem.Length - 1) + "ɾɪŋ";
        return stem + "ɪŋ";
    }

    (string?, int?) StemIng(string word, string? tag, double? stress, Context? ctx)
    {
        if (word.Length < 5 || !word.EndsWith("ing", StringComparison.Ordinal)) return (null, null);
        string stem;
        if (word.Length > 5 && IsKnown(word.Substring(0, word.Length - 3), tag)) stem = word.Substring(0, word.Length - 3);
        else if (IsKnown(word.Substring(0, word.Length - 3) + "e", tag)) stem = word.Substring(0, word.Length - 3) + "e";
        else if (word.Length > 5 && DoubledIng.IsMatch(word) && IsKnown(word.Substring(0, word.Length - 4), tag)) stem = word.Substring(0, word.Length - 4);
        else return (null, null);
        var (ps, rating) = Lookup(stem, tag, stress, ctx);
        return (Ing(ps), rating);
    }

    (string?, int?) GetWord(string word, string tag, double? stress, Context ctx)
    {
        var (sps, sr) = SpecialCase(word, tag, stress, ctx);
        if (sps != null) return (sps, sr);
        var wl = word.ToLowerInvariant();
        if (word.Length > 1 && IsAlpha(word.Replace("'", "")) && word != wl && (tag != "NNP" || word.Length > 7)
            && !golds.Contains(word.AsSpan()) && !silvers.Contains(word.AsSpan())
            && (IsUpper(word) || word.Substring(1) == word.Substring(1).ToLowerInvariant())
            && (golds.Contains(wl.AsSpan()) || silvers.Contains(wl.AsSpan())
                || StemS(wl, tag, stress, ctx).Item1 != null || StemEd(wl, tag, stress, ctx).Item1 != null || StemIng(wl, tag, stress, ctx).Item1 != null))
            word = wl;
        if (IsKnown(word, tag)) return Lookup(word, tag, stress, ctx);
        if (word.EndsWith("s'", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 2) + "'s", tag))
            return Lookup(word.Substring(0, word.Length - 2) + "'s", tag, stress, ctx);
        if (word.EndsWith("'", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 1), tag))
            return Lookup(word.Substring(0, word.Length - 1), tag, stress, ctx);
        var s = StemS(word, tag, stress, ctx);
        if (s.Item1 != null) return s;
        var ed = StemEd(word, tag, stress, ctx);
        if (ed.Item1 != null) return ed;
        var ing = StemIng(word, tag, stress ?? 0.5, ctx);
        if (ing.Item1 != null) return ing;
        return (null, null);
    }

    static bool IsCurrency(string word)
    {
        if (word.IndexOf('.') < 0) return true;
        if (word.Count(c => c == '.') > 1) return false;
        var cents = word.Split('.')[1];
        return cents.Length < 3 || cents.All(c => c == '0');
    }

    (string?, int?) GetNumber(string word, string? currency, bool isHead, string numFlags)
    {
        var m = NumberSuffix.Match(word);
        var suffix = m.Success ? m.Value : null;
        if (suffix != null) word = word.Substring(0, word.Length - suffix.Length);
        var result = new List<(string? P, int? R)>();
        if (word.StartsWith("-", StringComparison.Ordinal))
        {
            result.Add(Lookup("minus", null, null, null));
            word = word.Substring(1);
        }
        void Extend(string num, bool first = true, bool escape = false)
        {
            var source = escape ? num : NumberWords.Cardinal(decimal.Parse(num, CultureInfo.InvariantCulture));
            var splits = Regex.Split(source, "[^a-z]+");
            for (var i = 0; i < splits.Length; i++)
            {
                var w = splits[i];
                if (w != "and" || numFlags.Contains('&'))
                {
                    if (first && i == 0 && splits.Length > 1 && w == "one" && numFlags.Contains('a')) result.Add(("ə", 4));
                    else result.Add(Lookup(w, null, w == "point" ? -2 : null, null));
                }
                else if (w == "and" && numFlags.Contains('n') && result.Count > 0)
                    result[result.Count - 1] = (result[result.Count - 1].P + "ən", result[result.Count - 1].R);
            }
        }
        if (IsAsciiDigits(word) && suffix != null && Ordinals.Contains(suffix))
            Extend(NumberWords.Ordinal(decimal.Parse(word, CultureInfo.InvariantCulture)), escape: true);
        else if (result.Count == 0 && word.Length == 4 && (currency == null || !Currencies.ContainsKey(currency)) && IsAsciiDigits(word))
            Extend(NumberWords.Year(decimal.Parse(word, CultureInfo.InvariantCulture)), escape: true);
        else if (!isHead && word.IndexOf('.') < 0)
        {
            var num = word.Replace(",", "");
            if (num[0] == '0' || num.Length > 3)
                foreach (var n in num) Extend(n.ToString(), first: false);
            else if (num.Length == 3 && !num.EndsWith("00", StringComparison.Ordinal))
            {
                Extend(num[0].ToString());
                if (num[1] == '0')
                {
                    result.Add(Lookup("O", null, -2, null));
                    Extend(num[2].ToString(), first: false);
                }
                else Extend(num.Substring(1), first: false);
            }
            else Extend(num);
        }
        else if (word.Count(c => c == '.') > 1 || !isHead)
        {
            var first = true;
            foreach (var num in word.Replace(",", "").Split('.'))
            {
                if (num.Length == 0) { }
                else if (num[0] == '0' || (num.Length != 2 && num.Skip(1).Any(n => n != '0')))
                    foreach (var n in num) Extend(n.ToString(), first: false);
                else Extend(num, first: first);
                first = false;
            }
        }
        else if (currency != null && Currencies.TryGetValue(currency, out var units) && IsCurrency(word))
        {
            var parts = word.Replace(",", "").Split('.');
            var pairs = new List<(long Num, string Unit)>();
            for (var i = 0; i < Math.Min(parts.Length, 2); i++)
                pairs.Add((parts[i].Length == 0 ? 0 : long.Parse(parts[i], CultureInfo.InvariantCulture), i == 0 ? units.Unit : units.Sub));
            if (pairs.Count > 1)
            {
                if (pairs[1].Num == 0) pairs.RemoveAt(1);
                else if (pairs[0].Num == 0) pairs.RemoveAt(0);
            }
            for (var i = 0; i < pairs.Count; i++)
            {
                var (num, unit) = pairs[i];
                if (i > 0) result.Add(Lookup("and", null, null, null));
                Extend(num.ToString(CultureInfo.InvariantCulture), first: i == 0);
                result.Add(Math.Abs(num) != 1 && unit != "pence" ? StemS(unit + "s", null, null, null) : Lookup(unit, null, null, null));
            }
        }
        else
        {
            string text;
            if (IsAsciiDigits(word)) text = NumberWords.Cardinal(decimal.Parse(word, CultureInfo.InvariantCulture));
            else if (word.IndexOf('.') < 0)
                text = suffix != null && Ordinals.Contains(suffix)
                    ? NumberWords.Ordinal(decimal.Parse(word.Replace(",", ""), CultureInfo.InvariantCulture))
                    : NumberWords.Cardinal(decimal.Parse(word.Replace(",", ""), CultureInfo.InvariantCulture));
            else
            {
                var w = word.Replace(",", "");
                if (w[0] == '.') text = "point " + string.Join(" ", w.Substring(1).Select(n => NumberWords.Cardinal(n - '0')));
                else text = NumberWords.Decimal(w);
            }
            Extend(text, escape: true);
        }
        if (result.Count == 0 || result.Any(r => r.P == null)) return (null, null);
        var joined = string.Join(" ", result.Select(r => r.P));
        var rating = result.Min(r => r.R ?? 0);
        return suffix switch
        {
            "s" or "'s" => (S(joined), rating),
            "ed" or "'d" => (Ed(joined), rating),
            "ing" => (Ing(joined), rating),
            _ => (joined, rating),
        };
    }

    string? AppendCurrency(string? ps, string? currency)
    {
        if (currency == null || ps == null) return ps;
        if (!Currencies.TryGetValue(currency, out var units)) return ps;
        var c = StemS(units.Unit + "s", null, null, null).Item1;
        return c != null ? ps + " " + c : ps;
    }

    static bool IsNumber(string word, bool isHead)
    {
        if (!word.Any(c => c is >= '0' and <= '9')) return false;
        foreach (var s in new[] { "ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s" })
            if (word.EndsWith(s, StringComparison.Ordinal))
            {
                word = word.Substring(0, word.Length - s.Length);
                break;
            }
        for (var i = 0; i < word.Length; i++)
        {
            var c = word[i];
            if (c is >= '0' and <= '9' || c == ',' || c == '.' || (isHead && i == 0 && c == '-')) continue;
            return false;
        }
        return true;
    }

    (string?, int?) Word(Tok t, Context ctx)
    {
        var word = (t.Alias ?? t.Text).Replace('\u2018', '\'').Replace('\u2019', '\'');
        word = word.Normalize(NormalizationForm.FormKC);
        double? stress = IsLower(word) ? null : IsUpper(word) ? 2 : 0.5;
        var (ps, rating) = GetWord(word, t.Tag, stress, ctx);
        if (ps != null) return (ApplyStress(AppendCurrency(ps, t.Currency), t.Stress), rating);
        if (IsNumber(word, t.IsHead))
        {
            var (nps, nr) = GetNumber(word, t.Currency, t.IsHead, t.NumFlags);
            return (ApplyStress(nps, t.Stress), nr);
        }
        return (null, null);
    }

    static Context TokenContext(Context ctx, string? ps, Tok token)
    {
        var vowel = ctx.FutureVowel;
        if (!string.IsNullOrEmpty(ps))
        {
            foreach (var c in ps!)
            {
                var v = Vowels.IndexOf(c) >= 0;
                var cons = Consonants.IndexOf(c) >= 0;
                var p = NonQuotePuncts.IndexOf(c) >= 0;
                if (!v && !cons && !p) continue;
                vowel = p ? null : v;
                break;
            }
        }
        return new Context { FutureVowel = vowel, FutureTo = token.IsTo() };
    }

    static void ResolveTokens(List<Tok> tokens)
    {
        var text = new StringBuilder();
        for (var k = 0; k < tokens.Count - 1; k++) text.Append(tokens[k].Text).Append(tokens[k].Whitespace);
        text.Append(tokens[tokens.Count - 1].Text);
        var joined = text.ToString();
        var classes = new HashSet<int>();
        foreach (var c in joined)
        {
            if (SubtokenJunks.IndexOf(c) >= 0) continue;
            classes.Add(char.IsLetter(c) ? 0 : c is >= '0' and <= '9' ? 1 : 2);
        }
        var prespace = joined.Contains(' ') || joined.Contains('/') || classes.Count > 1;
        for (var i = 0; i < tokens.Count; i++)
        {
            var t = tokens[i];
            if (t.Phonemes == null)
            {
                if (i == tokens.Count - 1 && t.Text.Length == 1 && NonQuotePuncts.IndexOf(t.Text[0]) >= 0)
                {
                    t.Phonemes = t.Text;
                    t.Rating = 3;
                }
                else if (AllIn(t.Text, SubtokenJunks))
                {
                    t.Phonemes = "";
                    t.Rating = 3;
                }
            }
            else if (i > 0) t.Prespace = prespace;
        }
        if (prespace) return;
        var indices = new List<(bool P, int W, int I)>();
        for (var i = 0; i < tokens.Count; i++)
            if (!string.IsNullOrEmpty(tokens[i].Phonemes)) indices.Add((tokens[i].Phonemes!.IndexOf(Primary) >= 0, tokens[i].StressWeight(), i));
        if (indices.Count == 2 && tokens[indices[0].I].Text.Length == 1)
        {
            var i = indices[1].I;
            tokens[i].Phonemes = ApplyStress(tokens[i].Phonemes, -0.5);
            return;
        }
        if (indices.Count < 2 || indices.Count(x => x.P) <= (indices.Count + 1) / 2) return;
        var sorted = indices.OrderBy(x => x.P).ThenBy(x => x.W).ThenBy(x => x.I).Take(indices.Count / 2).ToList();
        foreach (var x in sorted) tokens[x.I].Phonemes = ApplyStress(tokens[x.I].Phonemes, -0.5);
    }

    static List<Tok> Tokenize(string text)
    {
        var tokens = new List<Tok>();
        var at = 0;
        text = text.TrimStart();
        while (at < text.Length)
        {
            var start = at;
            while (at < text.Length && !char.IsWhiteSpace(text[at])) at++;
            var chunk = ExpandTime(text.Substring(start, at - start));
            var wsStart = at;
            while (at < text.Length && char.IsWhiteSpace(text[at])) at++;
            var ws = at > wsStart ? " " : "";
            SplitChunk(chunk, ws, tokens);
        }
        TagContext(tokens);
        return tokens;
    }

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Modals = new(StringComparer.OrdinalIgnoreCase)
    {
        "to", "will", "would", "can", "could", "should", "must", "may", "might", "shall", "do", "does", "did", "don't", "doesn't", "didn't",
        "won't", "wouldn't", "can't", "cannot", "couldn't", "shouldn't", "mustn't", "please", "let's", "not", "never", "i'll", "you'll", "we'll", "they'll",
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Subjects = new(StringComparer.OrdinalIgnoreCase) { "i", "you", "we", "they", "he", "she", "it", "who" };
#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Perfects = new(StringComparer.OrdinalIgnoreCase)
    {
        "have", "has", "had", "having", "was", "were", "been", "be", "being", "is", "are", "am", "i've", "you've", "we've", "they've", "i'd", "he's", "she's", "it's",
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Determiners = new(StringComparer.OrdinalIgnoreCase)
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their", "some", "any", "no", "every", "each", "fresh", "new", "old", "good", "great",
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Complementizers = new(StringComparer.OrdinalIgnoreCase)
    {
        "so", "such", "said", "says", "say", "think", "thinks", "thought", "know", "knows", "knew", "believe", "believes", "believed", "hope", "hoped",
        "mean", "means", "meant", "sure", "now", "given", "except", "than", "realize", "realized", "show", "shows", "showed", "found", "feel", "felt", "way",
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> PronounsAfterThat = new(StringComparer.OrdinalIgnoreCase)
    {
        "i", "you", "we", "they", "he", "she", "it", "the", "a", "an", "there", "this", "these", "those", "my", "your", "our", "their", "his", "her", "its",
    };

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> ThatAsDeterminerNext = new(StringComparer.OrdinalIgnoreCase) { "is", "was", "'s", "will", "would", "can", "could", "does", "did", "has", "had" };

    static void TagContext(List<Tok> tokens)
    {
        string? previousTag = null;
        for (var i = 0; i < tokens.Count; i++)
        {
            var t = tokens[i];
            if (t.Tag != "NN") { previousTag = t.Tag; continue; }
            var prev = i > 0 && IsWordTag(tokens[i - 1].Tag) ? tokens[i - 1].Text : null;
            var next = i + 1 < tokens.Count && IsWordTag(tokens[i + 1].Tag) ? tokens[i + 1].Text : null;
            var lower = t.Text.ToLowerInvariant();
            if (lower.StartsWith("that'", StringComparison.Ordinal) || lower.StartsWith("that’", StringComparison.Ordinal)) t.Tag = "DT";
            else if (lower == "that")
            {
                if (next == null || ThatAsDeterminerNext.Contains(next)) t.Tag = "DT";
                else if ((prev != null && Complementizers.Contains(prev)) || PronounsAfterThat.Contains(next)) t.Tag = "IN";
                else t.Tag = "DT";
            }
            else if (prev != null && Modals.Contains(prev)) t.Tag = "VB";
            else if (prev != null && Perfects.Contains(prev)) t.Tag = "VBN";
            else if (prev != null && Subjects.Contains(prev)) t.Tag = "VBD";
            else if (prev != null && (Determiners.Contains(prev) || previousTag is "VB" or "VBD" or "VBN")) t.Tag = "NOUN";
            else if (i > 0 && tokens[i - 1].Tag == "RB") t.Tag = "VBD";
            previousTag = t.Tag;
        }
    }

    static bool IsWordTag(string tag) => tag is "NN" or "NNP" or "DT" or "TO" or "IN" or "PRP" or "CD" or "VB" or "VBD" or "VBN" or "NOUN" or "RB";

    static readonly Regex Clock = new(@"^(\d{1,2}):(\d{2})([.,!?;]*)$", RegexOptions.CultureInvariant);

    static string ExpandTime(string chunk)
    {
        var m = Clock.Match(chunk);
        if (!m.Success) return chunk;
        var hour = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
        var minute = int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture);
        if (hour > 24 || minute > 59) return chunk;
        var words = NumberWords.Cardinal(hour);
        if (minute == 0) words += " o'clock";
        else if (minute < 10) words += " oh " + NumberWords.Cardinal(minute);
        else words += " " + NumberWords.Cardinal(minute);
        return words + m.Groups[3].Value;
    }

    const string LeadingPunct = "\"“‘'([{$£€#…—–-";
    const string TrailingPunct = "\"”’')]}.,;:!?…—–%";

    static void SplitChunk(string chunk, string ws, List<Tok> tokens)
    {
        if (chunk.Length > 0 && LeadingPunct.IndexOf(chunk[0]) < 0 &&
            TrailingPunct.IndexOf(chunk[chunk.Length - 1]) < 0)
        {
            tokens.Add(new Tok { Text = chunk, Tag = WordTag(chunk), Whitespace = ws });
            return;
        }
        var lead = new List<Tok>();
        var trail = new List<Tok>();
        var core = chunk;
        while (core.Length > 0 && LeadingPunct.IndexOf(core[0]) >= 0)
        {
            var c = core[0];
            if (c == '-' && core.Length > 1 && char.IsDigit(core[1])) break;
            if ((c == '\'' || c == '‘') && core.Length > 1 && char.IsLetter(core[1]) && !core.EndsWith("'", StringComparison.Ordinal)) break;
            if (c is '…' or '—' or '–' && core.Length > 1 && core[1] == c)
            {
                var run = 1;
                while (run < core.Length && core[run] == c) run++;
                lead.Add(Punct(core.Substring(0, run), true));
                core = core.Substring(run);
                continue;
            }
            lead.Add(Punct(c.ToString(), true));
            core = core.Substring(1);
        }
        while (core.Length > 0 && TrailingPunct.IndexOf(core[core.Length - 1]) >= 0)
        {
            var c = core[core.Length - 1];
            if (c == '.' && core.Length > 1 && KeepsDot(core)) break;
            if ((c == '\'' || c == '’') && core.Length > 1 && core[core.Length - 2] == 's') break;
            var run = 1;
            if (c == '.')
                while (run < core.Length && core[core.Length - 1 - run] == '.') run++;
            var piece = core.Substring(core.Length - run);
            trail.Insert(0, Punct(run == 3 && c == '.' ? "..." : piece, false));
            core = core.Substring(0, core.Length - run);
        }
        tokens.AddRange(lead);
        if (core.Length > 0) tokens.Add(new Tok { Text = core, Tag = WordTag(core) });
        tokens.AddRange(trail);
        if (tokens.Count > 0) tokens[tokens.Count - 1].Whitespace = ws;
    }

    static bool KeepsDot(string core)
    {
        var body = core.TrimEnd('.');
        if (body.Length == 0) return false;
        if (body.Contains('.') && IsAlpha(body.Replace(".", ""))) return true;
        return Abbreviations.Contains(core);
    }

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    static readonly HashSet<string> Abbreviations = new(StringComparer.Ordinal)
    {
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "Mt.", "Ft.", "Gen.", "Gov.", "Sen.", "Rep.", "Rev.", "Capt.", "Lt.", "Col.", "Sgt.",
        "vs.", "etc.", "e.g.", "i.e.", "Inc.", "Ltd.", "Co.", "Corp.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.",
        "No.", "Ave.", "Blvd.", "Rd.", "approx.", "dept.", "est.", "fig.", "vol.", "U.S.", "U.K.",
    };

    static Tok Punct(string text, bool leading)
    {
        var tag = text switch
        {
            "." or "!" or "?" or "..." => ".",
            "," => ",",
            ";" or ":" or "—" or "–" or "-" or "…" => ":",
            "(" or "[" or "{" => "-LRB-",
            ")" or "]" or "}" => "-RRB-",
            "\"" => leading ? "``" : "''",
            "“" => "``",
            "”" => "''",
            "$" or "£" or "€" => "$",
            "%" => "NN",
            "#" => "#",
            _ => text.Length > 1 && text[0] is '…' or '—' ? ":" : "NFP",
        };
        return new Tok { Text = text, Tag = tag };
    }

    static string WordTag(string core)
    {
        if (IsNumber(core, true)) return "CD";
        if (core == "I") return "PRP";
        if (core is "a" or "A" or "an" or "An" or "the" or "The") return "DT";
        if (core is "to" or "To") return "TO";
        if (core is "in" or "In" or "vs" or "vs.") return "IN";
        if (core.Length > 1 && IsAlpha(core) && IsUpper(core)) return "NNP";
        return "NN";
    }

    // This strictly bounded ASCII subset is one entire Subtoken match:
    // no camel-case split, punctuation, digit, contraction or Unicode case rules.
    static bool PlainAsciiWord(string text)
    {
        if (text.Length == 0 || !(text[0] is >= 'a' and <= 'z' or >= 'A' and <= 'Z')) return false;
        for (int j = 1; j < text.Length; j++)
            if (text[j] < 'a' || text[j] > 'z') return false;
        return true;
    }

    static List<List<Tok>> Retokenize(List<Tok> tokens)
    {
        var words = new List<List<Tok>>();
        var open = new HashSet<List<Tok>>(ReferenceComparer.Instance);
        string? currency = null;
        for (var i = 0; i < tokens.Count; i++)
        {
            var token = tokens[i];
            List<Tok> ts;
            if (token.Alias == null && token.Phonemes == null && PlainAsciiWord(token.Text))
            {
                var c = token.Copy();
                c.Whitespace = "";
                c.IsHead = true;
                c.Prespace = false;
                ts = new List<Tok> { c };
            }
            else if (token.Alias == null && token.Phonemes == null)
            {
                ts = new List<Tok>();
                var j = 0;
                foreach (Match m in Subtoken.Matches(token.Text))
                {
                    j++;
                    var c = token.Copy();
                    c.Text = m.Value;
                    if (!PunctTags.Contains(token.Tag) && m.Length != token.Text.Length)
                        c.Tag = AllIn(m.Value, "—–()[]{}\"“”…") ? Punct(m.Value, j == 1).Tag : WordTag(m.Value);
                    c.Whitespace = "";
                    c.IsHead = true;
                    c.Prespace = false;
                    ts.Add(c);
                }
                if (ts.Count == 0) continue;
            }
            else ts = new List<Tok> { token };
            ts[ts.Count - 1].Whitespace = token.Whitespace;
            for (var j = 0; j < ts.Count; j++)
            {
                var t = ts[j];
                if (t.Alias != null || t.Phonemes != null) { }
                else if (t.Tag == "$" && Currencies.ContainsKey(t.Text))
                {
                    currency = t.Text;
                    t.Phonemes = "";
                    t.Rating = 4;
                }
                else if (t.Tag == ":" && t.Text is "-" or "–")
                {
                    t.Phonemes = "—";
                    t.Rating = 3;
                }
                else if (PunctTags.Contains(t.Tag) && !t.Text.All(c => char.ToLowerInvariant(c) is >= 'a' and <= 'z'))
                {
                    t.Phonemes = PunctTagPhonemes.TryGetValue(t.Tag, out var pp) ? pp : new string(t.Text.Where(c => Puncts.IndexOf(c) >= 0).ToArray());
                    t.Rating = 4;
                }
                else if (currency != null)
                {
                    if (t.Tag != "CD") currency = null;
                    else if (j + 1 == ts.Count && (i + 1 == tokens.Count || tokens[i + 1].Tag != "CD")) t.Currency = currency;
                }
                else if (0 < j && j < ts.Count - 1 && t.Text == "2" && ts[j - 1].Text.Length > 0 && ts[j + 1].Text.Length > 0
                    && char.IsLetter(ts[j - 1].Text[ts[j - 1].Text.Length - 1]) && char.IsLetter(ts[j + 1].Text[0]))
                    t.Alias = "to";
                if (t.Alias != null || t.Phonemes != null) words.Add(new List<Tok> { t });
                else if (words.Count > 0 && open.Contains(words[words.Count - 1]) && words[words.Count - 1][words[words.Count - 1].Count - 1].Whitespace.Length == 0)
                {
                    t.IsHead = false;
                    words[words.Count - 1].Add(t);
                }
                else
                {
                    var g = new List<Tok> { t };
                    if (t.Whitespace.Length == 0) open.Add(g);
                    words.Add(g);
                }
            }
        }
        return words;
    }

    sealed class ReferenceComparer : IEqualityComparer<List<Tok>>
    {
#if NEEDLE_SOURCE_HOST
        [NoAutoStaticsCleanup]
#endif
        public static readonly ReferenceComparer Instance = new();
        public bool Equals(List<Tok>? x, List<Tok>? y) => ReferenceEquals(x, y);
        public int GetHashCode(List<Tok> obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }
}
}

namespace Unity.Scripting.LifecycleManagement
{
    [System.AttributeUsage(System.AttributeTargets.Field | System.AttributeTargets.Property)]
    file sealed class NoAutoStaticsCleanupAttribute : System.Attribute
    {
    }
}

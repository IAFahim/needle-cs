using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;

namespace Needle;

public sealed class Plx3Lexicon
{
    const char Primary = 'ˈ';
    const char Secondary = 'ˌ';
    const string Stresses = "ˌˈ";
    const string Vowels = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
    const string Consonants = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
    const string UsTaus = "AIOWYiuæɑəɛɪɹʊʌ";
    const string Puncts = ";:,.!?—…\"“”";
    const string NonQuotePuncts = ";:,.!?—…";
    const string Diphthongs = "AIOQWYʤʧ";
    const string SubtokenJunks = "',-._‘’/";
    const string PreChars = "\"“‘([{$£€";
    const string PostChars = "\"”)]}.,;:!?…";

    readonly int dim;
    readonly int hidden;
    readonly int blocks;
    readonly int kernel;
    readonly int dilMode;
    readonly bool loCap;
    readonly int blockSz;
    readonly int entryCount;
    readonly string[] phons;
    readonly string[] alpha;
    readonly Dictionary<char, int> charToId;

    readonly float[] emb;
    readonly float[] upDwW;
    readonly float[] upDwB;
    readonly float[] upPwW;
    readonly float[] upPwB;
    readonly BlockWeights[] blockWeights;
    readonly float[] normG;
    readonly float[] normB;
    readonly float[] outW;
    readonly float[] outB;

    readonly byte[] plens;
    readonly byte[] ksufs;
    readonly byte[] modes;
    readonly byte[] pres;
    readonly byte[] dels;
    readonly byte[] mids;
    readonly string[] jsons;
    readonly object?[] parsedJsons;
    readonly int[] bkoff;
    readonly int[] bmoff;
    readonly int[] bpoff;
    readonly string[] headK;
    readonly string[] headLo;

    readonly Dictionary<int, DecodedBlock> blockCache = new();
    readonly Dictionary<string, object?> rawCache = new(StringComparer.Ordinal);
    readonly Dictionary<string, string> nnCache = new(StringComparer.Ordinal);

    readonly (string Suf, string Phon)[] suffixRules =
    {
        ("ness", "nəs"), ("less", "ləs"), ("ment", "mənt"), ("ly", "li"), ("ful", "fəl"),
        ("ship", "ʃɪp"), ("like", "lIk"), ("hood", "hʊd"), ("ward", "wəɹd"), ("wards", "wəɹdz"),
        ("wise", "wIz"), ("able", "əbəl"), ("ist", "ɪst"), ("ism", "ɪzəm"), ("est", "əst"),
        ("er", "əɹ"), ("ers", "əɹz"), ("ing", "ɪŋ"), ("ings", "ɪŋz"), ("ed", "d"),
    };

    readonly (string Pre, string Phon)[] prefixRules =
    {
        ("un", "ʌn"), ("non", "nɑn"), ("re", "ɹi"), ("pre", "pɹi"), ("dis", "dɪs"),
        ("mis", "mɪs"), ("over", "ˌOvəɹ"), ("under", "ˌʌndəɹ"), ("out", "ˌWt"),
        ("sub", "sʌb"), ("anti", "ˌænti"), ("semi", "sˌɛmi"), ("super", "sˌupəɹ"),
        ("inter", "ˌɪntəɹ"), ("multi", "mˌʌlti"), ("post", "pˌOst"), ("auto", "ˌɔtO"),
    };

    readonly string[] ordinals = { "st", "nd", "rd", "th" };

    sealed class BlockWeights
    {
        public float[] DwW = Array.Empty<float>();
        public float[] DwB = Array.Empty<float>();
        public float[] LnG = Array.Empty<float>();
        public float[] LnB = Array.Empty<float>();
        public float[] Pw1W = Array.Empty<float>();
        public float[] Pw1B = Array.Empty<float>();
        public float[] Pw2W = Array.Empty<float>();
        public float[] Pw2B = Array.Empty<float>();
    }

    sealed class DecodedBlock
    {
        public string[] Keys = Array.Empty<string>();
        public int[] MOffs = Array.Empty<int>();
        public int[] PIdxs = Array.Empty<int>();
        public int StartIndex;
    }

    sealed class Tok
    {
        public bool IsPunct;
        public string Text = "";
        public string? Phonemes;
        public string? Currency;
        public string Whitespace = "";
        public List<string> Subs = new();
    }

    struct Context
    {
        public bool? FutureVowel;
        public bool FutureTo;
        public bool NextIsWord;
    }

    Plx3Lexicon(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 76 || bytes[0] != (byte)'P' || bytes[1] != (byte)'L' || bytes[2] != (byte)'X' || bytes[3] != (byte)'3')
            throw new InvalidDataException("Input is not a PLX3 lexicon file.");
        uint flags = ReadU32(bytes, 4);
        int ver = (int)((flags >> 8) & 0xFF);
        if (ver != 3) throw new InvalidDataException($"Unsupported PLX3 version {ver}.");
        loCap = (flags & 2) != 0;
        dilMode = (int)((flags >> 2) & 1);
        blockSz = (int)((flags >> 16) & 0xFF);
        if (blockSz == 0) blockSz = 64;

        dim = (int)ReadU32(bytes, 8);
        hidden = (int)ReadU32(bytes, 12);
        blocks = (int)ReadU32(bytes, 16);
        kernel = (int)ReadU32(bytes, 20);
        int nChars = (int)ReadU32(bytes, 24);
        int nPhons = (int)ReadU32(bytes, 28);
        entryCount = (int)ReadU32(bytes, 32);
        int cLen = (int)ReadU32(bytes, 36);
        int pLen = (int)ReadU32(bytes, 40);
        int aLen = (int)ReadU32(bytes, 44);
        int qLen = (int)ReadU32(bytes, 48);
        int f16BlobLen = (int)ReadU32(bytes, 52);
        int kLen = (int)ReadU32(bytes, 56);
        int nPatch = (int)ReadU32(bytes, 60);
        int midLen = (int)ReadU32(bytes, 64);
        int jLen = (int)ReadU32(bytes, 68);
        int nF16 = (int)ReadU32(bytes, 72);

        int off = 76;
        string charsStr = Encoding.UTF8.GetString(bytes.Slice(off, cLen)); off += cLen;
        string phonsStr = Encoding.UTF8.GetString(bytes.Slice(off, pLen)); off += pLen;
        string alphaStr = Encoding.UTF8.GetString(bytes.Slice(off, aLen)); off += aLen;

        charToId = new Dictionary<char, int>(charsStr.Length);
        int ci = 0;
        for (int i = 0; i < charsStr.Length; i++)
        {
            if (char.IsHighSurrogate(charsStr[i]) && i + 1 < charsStr.Length) i++;
            charToId[charsStr[i]] = ci + 3;
            ci++;
        }
        phons = SplitRunes(phonsStr);
        alpha = SplitRunes(alphaStr);

        var qCodes = bytes.Slice(off, qLen).ToArray(); off += qLen;
        var f16Vals = new float[nF16];
        for (int i = 0; i < nF16; i++)
        {
            ushort h = (ushort)(bytes[off + i] | (bytes[off + nF16 + i] << 8));
            f16Vals[i] = MesmModel.F16ToF32(h);
        }
        off += f16BlobLen;

        int qp = 0;
        int fp = 0;
        float[] ReadF16(int count)
        {
            var arr = new float[count];
            Array.Copy(f16Vals, fp, arr, 0, count);
            fp += count;
            return arr;
        }
        float[] ReadQ(int r, int c)
        {
            var sc = ReadF16(r);
            var arr = new float[r * c];
            for (int row = 0; row < r; row++)
            {
                float s = sc[row];
                int rowBase = row * c;
                for (int col = 0; col < c; col++)
                    arr[rowBase + col] = (sbyte)qCodes[qp++] * s;
            }
            return arr;
        }

        int d = dim;
        int hd = hidden;
        int v = phons.Length + 1;
        emb = ReadQ(nChars + 3, d);
        upDwW = ReadQ(d, 5);
        upDwB = ReadF16(d);
        upPwW = ReadQ(2 * d, d);
        upPwB = ReadF16(2 * d);
        blockWeights = new BlockWeights[blocks];
        for (int i = 0; i < blocks; i++)
        {
            blockWeights[i] = new BlockWeights
            {
                DwW = ReadQ(d, kernel),
                DwB = ReadF16(d),
                LnG = ReadF16(d),
                LnB = ReadF16(d),
                Pw1W = ReadQ(hd, d),
                Pw1B = ReadF16(hd),
                Pw2W = ReadQ(d, hd),
                Pw2B = ReadF16(d),
            };
        }
        normG = ReadF16(d);
        normB = ReadF16(d);
        outW = ReadQ(v, d);
        outB = ReadF16(v);

        plens = bytes.Slice(off, entryCount).ToArray(); off += entryCount;
        ksufs = bytes.Slice(off, kLen).ToArray(); off += kLen;
        modes = bytes.Slice(off, entryCount).ToArray(); off += entryCount;
        pres = bytes.Slice(off, nPatch).ToArray(); off += nPatch;
        dels = bytes.Slice(off, nPatch).ToArray(); off += nPatch;
        mids = bytes.Slice(off, midLen).ToArray(); off += midLen;
        if (jLen > 0)
        {
            jsons = Encoding.UTF8.GetString(bytes.Slice(off, jLen)).Split('\n');
            parsedJsons = new object?[jsons.Length];
        }
        else
        {
            jsons = Array.Empty<string>();
            parsedJsons = Array.Empty<object?>();
        }

        int nBlk = (entryCount + blockSz - 1) / blockSz;
        bkoff = new int[nBlk];
        bmoff = new int[nBlk];
        bpoff = new int[nBlk];
        headK = new string[nBlk];
        headLo = new string[nBlk];
        int kp = 0, mp = 0, pi = 0;
        for (int i = 0; i < entryCount; i++)
        {
            if (i % blockSz == 0)
            {
                int bi = i / blockSz;
                bkoff[bi] = kp;
                bmoff[bi] = mp;
                bpoff[bi] = pi;
                int ke = kp;
                while (ksufs[ke] != 0) ke++;
                string kstr = Encoding.UTF8.GetString(ksufs, kp, ke - kp);
                headK[bi] = kstr;
                headLo[bi] = kstr.ToLowerInvariant();
                kp = ke + 1;
            }
            else
            {
                while (ksufs[kp++] != 0) { }
            }
            byte md = modes[i];
            if (md == 255) mp += 2;
            else if (md == 254)
            {
                while (true)
                {
                    if ((uint)mp >= (uint)mids.Length)
                        throw new InvalidDataException($"PLX3 absolute pronunciation at entry {i} is missing its terminator.");
                    byte symbol = mids[mp++];
                    if (symbol == 0) break;
                    if (symbol > alpha.Length)
                        throw new InvalidDataException($"PLX3 absolute pronunciation at entry {i} has alphabet index {symbol} outside 1..{alpha.Length}.");
                }
            }
            else { pi++; mp += md; }
        }
    }

    public static Plx3Lexicon Load(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("Expected PLX3 path.", nameof(path));
        return Load(File.ReadAllBytes(path));
    }

    public static Plx3Lexicon Load(ReadOnlySpan<byte> bytes) => new(bytes);

    static uint ReadU32(ReadOnlySpan<byte> b, int off) =>
        (uint)(b[off] | (b[off + 1] << 8) | (b[off + 2] << 16) | (b[off + 3] << 24));

    static string[] SplitRunes(string s)
    {
        var list = new List<string>(s.Length);
        for (int i = 0; i < s.Length; i++)
        {
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length)
            {
                list.Add(s.Substring(i, 2));
                i++;
            }
            else list.Add(s.Substring(i, 1));
        }
        return list.ToArray();
    }

    public string Phonemize(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "";
        var toks = Tokenize(NormalizeSpaces(text));
        var ctx = new Context { FutureVowel = null, FutureTo = false, NextIsWord = false };
        for (int i = toks.Count - 1; i >= 0; i--)
        {
            var t = toks[i];
            if (t.IsPunct)
            {
                ctx = NextContext(ctx, t.Phonemes, t.Text);
                ctx.NextIsWord = false;
                continue;
            }
            var w = t.Subs;
            var ps = new string?[w.Count];
            int left = 0;
            int right = w.Count;
            bool fallback = false;
            while (left < right)
            {
                var sb = new StringBuilder();
                for (int k = left; k < right; k++) sb.Append(w[k]);
                string merged = sb.ToString();
                string? p = LookupLexicon(merged, left == 0, right == w.Count ? t.Currency : null, ctx);
                if (p != null)
                {
                    ps[left] = p;
                    for (int k = left + 1; k < right; k++) ps[k] = "";
                    ctx = NextContext(ctx, p, merged);
                    ctx.NextIsWord = true;
                    right = left;
                    left = 0;
                }
                else if (left + 1 < right) left++;
                else
                {
                    right--;
                    if (ps[right] == null)
                    {
                        if (AllIn(w[right], SubtokenJunks)) ps[right] = "";
                        else { fallback = true; break; }
                    }
                    left = 0;
                }
            }
            if (fallback)
            {
                var joined = string.Concat(w);
                t.Phonemes = PredictFallback(joined);
                ctx = NextContext(ctx, t.Phonemes, joined);
                ctx.NextIsWord = true;
            }
            else
            {
                t.Phonemes = w.Count == 1 ? ps[0] : ResolveGroup(w, ps);
            }
        }
        var output = new StringBuilder();
        foreach (var t in toks) output.Append(t.Phonemes ?? "").Append(t.Whitespace);
        return output.ToString().Trim().Replace('ɾ', 'T').Replace('ʔ', 't');
    }

    public string? LookupWord(string word)
    {
        var v = Get(word);
        if (v is string s) return s;
        if (v is Dictionary<string, string?> d)
        {
            if (d.TryGetValue("DEFAULT", out var def)) return def;
        }
        return null;
    }

    string PredictFallback(string word)
    {
        string? hit = LookupWord(word);
        if (hit != null) return hit;
        string? p = PredictNn(NnKey(word));
        return p ?? "";
    }

    string NnKey(string w)
    {
        if (loCap && w.Length >= 2)
        {
            string lo = w.ToLowerInvariant();
            string cap = char.ToUpperInvariant(w[0]) + lo.Substring(1);
            if (w == cap && w != lo) return lo;
        }
        return w;
    }

    string? PredictNn(string word)
    {
        if (word.Length < 2 || !HasVowelLetter(word)) return null;
        if (nnCache.TryGetValue(word, out var cached)) return cached;
        var ids = new List<int>(word.Length + 2) { 1 };
        for (int i = 0; i < word.Length; i++)
        {
            if (!charToId.TryGetValue(word[i], out int cid)) return null;
            ids.Add(cid);
        }
        ids.Add(2);
        int l = ids.Count;
        int d = dim;
        int hd = hidden;
        int d2 = 2 * d;
        int tLen = 2 * l;

        var e = new float[l * d];
        for (int t = 0; t < l; t++) Array.Copy(emb, ids[t] * d, e, t * d, d);

        var edw = new float[l * d];
        for (int t = 0; t < l; t++)
        {
            int off = t * d;
            for (int c = 0; c < d; c++)
            {
                float s = upDwB[c];
                int w0 = c * 5;
                for (int j = 0; j < 5; j++)
                {
                    int ti = t + j - 2;
                    if ((uint)ti < (uint)l) s += e[ti * d + c] * upDwW[w0 + j];
                }
                edw[off + c] = s;
            }
        }

        var h = new float[tLen * d];
        for (int t = 0; t < l; t++)
        {
            int off = t * d;
            for (int oc = 0; oc < d2; oc++)
            {
                float s = upPwB[oc];
                int r = oc * d;
                for (int ic = 0; ic < d; ic++) s += edw[off + ic] * upPwW[r + ic];
                h[(2 * t + (oc & 1)) * d + (oc >> 1)] = Gelu(s);
            }
        }

        var dwOut = new float[tLen * d];
        var mid = new float[hd];
        int kh = kernel >> 1;
        for (int bi = 0; bi < blocks; bi++)
        {
            var bw = blockWeights[bi];
            int dil = dilMode != 0 ? (1 << (bi % 3)) : ((bi & 1) != 0 ? 2 : 1);
            for (int t = 0; t < tLen; t++)
            {
                int off = t * d;
                for (int c = 0; c < d; c++)
                {
                    float s = bw.DwB[c];
                    int w0 = c * kernel;
                    for (int j = 0; j < kernel; j++)
                    {
                        int ti = t + (j - kh) * dil;
                        if ((uint)ti < (uint)tLen) s += h[ti * d + c] * bw.DwW[w0 + j];
                    }
                    dwOut[off + c] = s;
                }
            }
            for (int t = 0; t < tLen; t++)
            {
                int off = t * d;
                float mu = 0f;
                for (int c = 0; c < d; c++) mu += dwOut[off + c];
                mu /= d;
                float va = 0f;
                for (int c = 0; c < d; c++)
                {
                    float diff = dwOut[off + c] - mu;
                    va += diff * diff;
                }
                float rs = 1f / MathF.Sqrt(va / d + 1e-5f);
                for (int c = 0; c < d; c++) dwOut[off + c] = (dwOut[off + c] - mu) * rs * bw.LnG[c] + bw.LnB[c];
                for (int o = 0; o < hd; o++)
                {
                    float s = bw.Pw1B[o];
                    int r = o * d;
                    for (int c = 0; c < d; c++) s += dwOut[off + c] * bw.Pw1W[r + c];
                    mid[o] = Gelu(s);
                }
                for (int o = 0; o < d; o++)
                {
                    float s = bw.Pw2B[o];
                    int r = o * hd;
                    for (int c = 0; c < hd; c++) s += mid[c] * bw.Pw2W[r + c];
                    h[off + o] += s;
                }
            }
        }

        int v = phons.Length + 1;
        var tmp = new float[d];
        int prev = 0;
        var sb = new StringBuilder();
        for (int t = 0; t < tLen; t++)
        {
            int off = t * d;
            float mu = 0f;
            for (int c = 0; c < d; c++) mu += h[off + c];
            mu /= d;
            float va = 0f;
            for (int c = 0; c < d; c++)
            {
                float diff = h[off + c] - mu;
                va += diff * diff;
            }
            float rs = 1f / MathF.Sqrt(va / d + 1e-5f);
            for (int c = 0; c < d; c++) tmp[c] = (h[off + c] - mu) * rs * normG[c] + normB[c];
            int bestI = 0;
            float bestV = -1e30f;
            for (int o = 0; o < v; o++)
            {
                float s = outB[o];
                int r = o * d;
                for (int c = 0; c < d; c++) s += tmp[c] * outW[r + c];
                if (s > bestV) { bestV = s; bestI = o; }
            }
            if (bestI != 0 && bestI != prev) sb.Append(phons[bestI - 1]);
            prev = bestI;
        }
        string result = sb.ToString();
        if (nnCache.Count > 4096) nnCache.Clear();
        nnCache[word] = result;
        return result;
    }

    static float Gelu(float x) => 0.5f * x * (1f + VectorMath.Erf(x * 0.7071067811865475f));

    DecodedBlock DecodeBlock(int bi)
    {
        if (blockCache.TryGetValue(bi, out var cached)) return cached;
        int i0 = bi * blockSz;
        int i1 = Math.Min(i0 + blockSz, entryCount);
        int cnt = i1 - i0;
        var ks = new string[cnt];
        var moffs = new int[cnt];
        var pidxs = new int[cnt];
        int kp = bkoff[bi], mp = bmoff[bi], pi = bpoff[bi];
        string prevK = "";
        for (int j = 0; j < cnt; j++)
        {
            int i = i0 + j;
            int ke = kp;
            while (ksufs[ke] != 0) ke++;
            string suf = Encoding.UTF8.GetString(ksufs, kp, ke - kp);
            kp = ke + 1;
            int pl = plens[i];
            string k = pl > 0 ? prevK.Substring(0, pl) + suf : suf;
            ks[j] = k;
            prevK = k;
            byte md = modes[i];
            moffs[j] = mp;
            if (md == 255) { pidxs[j] = -1; mp += 2; }
            else if (md == 254) { pidxs[j] = -1; while (mids[mp++] != 0) { } }
            else { pidxs[j] = pi++; mp += md; }
        }
        var blk = new DecodedBlock { Keys = ks, MOffs = moffs, PIdxs = pidxs, StartIndex = i0 };
        if (blockCache.Count > 512) blockCache.Clear();
        blockCache[bi] = blk;
        return blk;
    }

    object? RawExact(string w)
    {
        string wl = w.ToLowerInvariant();
        int lo = 0, hi = headLo.Length - 1, bi = -1;
        while (lo <= hi)
        {
            int m = (lo + hi) >> 1;
            int cmp = string.CompareOrdinal(headLo[m], wl);
            if (cmp < 0 || (cmp == 0 && string.CompareOrdinal(headK[m], w) <= 0)) { bi = m; lo = m + 1; }
            else hi = m - 1;
        }
        if (bi < 0) return null;
        var blk = DecodeBlock(bi);
        for (int j = 0; j < blk.Keys.Length; j++)
        {
            if (blk.Keys[j] != w) continue;
            int i = blk.StartIndex + j;
            byte md = modes[i];
            int mp = blk.MOffs[j];
            if (md == 255)
            {
                int jidx = mids[mp] | (mids[mp + 1] << 8);
                if (parsedJsons[jidx] == null)
                    parsedJsons[jidx] = ParseTagMap(jsons[jidx]);
                return parsedJsons[jidx];
            }
            if (md == 254)
            {
                var sb = new StringBuilder();
                int q = mp;
                while (true)
                {
                    byte b = mids[q++];
                    if (b == 0) break;
                    sb.Append(alpha[b - 1]);
                }
                return sb.ToString();
            }
            int pi = blk.PIdxs[j];
            int pre = pres[pi];
            int del = dels[pi];
            var midSb = new StringBuilder();
            for (int q = 0; q < md; q++) midSb.Append(alpha[mids[mp + q] - 1]);
            string pr = PredictNn(NnKey(w)) ?? "";
            int safePre = Math.Min(pre, pr.Length);
            int safeEnd = Math.Min(safePre + del, pr.Length);
            return pr.Substring(0, safePre) + midSb + pr.Substring(safeEnd);
        }
        return null;
    }

    static Dictionary<string, string?> ParseTagMap(string json)
    {
        var obj = JsonValue.Parse(json.AsSpan());
        var dict = new Dictionary<string, string?>(StringComparer.Ordinal);
        if (obj.Kind == JsonKind.Object)
        {
            foreach (var mem in obj.Members)
                dict[mem.Key] = mem.Value.Kind == JsonKind.Null ? null : mem.Value.Text;
        }
        return dict;
    }

    string? Plain(string w) => RawExact(w) as string;

    string? Morph(string w)
    {
        int n = w.Length;
        if (n >= 3 && w.EndsWith("s", StringComparison.Ordinal))
        {
            if (!w.EndsWith("ss", StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(0, n - 1));
                if (b != null) return SuffixS(b);
            }
            if (w.EndsWith("'s", StringComparison.Ordinal) || (n > 4 && w.EndsWith("es", StringComparison.Ordinal) && !w.EndsWith("ies", StringComparison.Ordinal)))
            {
                var b = Plain(w.Substring(0, n - 2));
                if (b != null) return SuffixS(b);
            }
            if (n > 4 && w.EndsWith("ies", StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(0, n - 3) + "y");
                if (b != null) return SuffixS(b);
            }
        }
        if (n >= 4 && w.EndsWith("d", StringComparison.Ordinal))
        {
            if (!w.EndsWith("dd", StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(0, n - 1));
                if (b != null) return SuffixEd(b);
            }
            if (n > 4 && w.EndsWith("ed", StringComparison.Ordinal) && !w.EndsWith("eed", StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(0, n - 2));
                if (b != null) return SuffixEd(b);
            }
            if (n > 5 && w.EndsWith("ied", StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(0, n - 3) + "y");
                if (b != null) return SuffixEd(b);
            }
        }
        if (n >= 5 && w.EndsWith("ing", StringComparison.Ordinal))
        {
            if (n > 5)
            {
                var b = Plain(w.Substring(0, n - 3));
                if (b != null) return SuffixIng(b);
            }
            var b2 = Plain(w.Substring(0, n - 3) + "e");
            if (b2 != null) return SuffixIng(b2);
            if (n > 6 && w[n - 4] == w[n - 5])
            {
                var b3 = Plain(w.Substring(0, n - 4));
                if (b3 != null) return SuffixIng(b3);
            }
        }
        foreach (var (suf, psuf) in suffixRules)
        {
            if (n > suf.Length + 2 && w.EndsWith(suf, StringComparison.Ordinal))
            {
                string bk = w.Substring(0, n - suf.Length);
                var b = Plain(bk);
                if (b != null) return b + psuf;
                if (bk.EndsWith("i", StringComparison.Ordinal) && suf is "ness" or "ly" or "less" or "ful" or "ment" or "est" or "er")
                {
                    var b2 = Plain(bk.Substring(0, bk.Length - 1) + "y");
                    if (b2 != null) return b2 + psuf;
                }
            }
        }
        foreach (var (pre, ppre) in prefixRules)
        {
            if (n > pre.Length + 2 && w.StartsWith(pre, StringComparison.Ordinal))
            {
                var b = Plain(w.Substring(pre.Length));
                if (b != null) return ppre + b;
            }
        }
        return null;
    }

    object? Get(string w)
    {
        if (rawCache.TryGetValue(w, out var hit)) return hit;
        object? v = RawExact(w);
        if (v != null) { CacheRaw(w, v); return v; }
        string? twin = null;
        if (w.Length >= 2)
        {
            string lo = w.ToLowerInvariant();
            string cap = char.ToUpperInvariant(w[0]) + lo.Substring(1);
            if (w == cap && w != lo) twin = lo;
            else if (w == lo && w != cap) twin = cap;
            if (twin != null)
            {
                v = RawExact(twin);
                if (v != null) { CacheRaw(w, v); return v; }
            }
        }
        if (twin != null && w[0] != char.ToLowerInvariant(w[0]))
        {
            v = Morph(twin) ?? Morph(w);
        }
        else
        {
            v = Morph(w);
            if (v == null && twin != null) v = Morph(twin);
        }
        if (v == null) v = PredictNn(NnKey(w));
        if (v != null && w.Length > 3 && w.EndsWith("'s", StringComparison.Ordinal))
        {
            var baseEntry = Get(w.Substring(0, w.Length - 2));
            if (baseEntry != null)
            {
                string? ownDefault = baseEntry is string bs ? SuffixS(bs) : null;
                Dictionary<string, string?>? ownMap = null;
                if (baseEntry is Dictionary<string, string?> bm)
                {
                    ownMap = new Dictionary<string, string?>(StringComparer.Ordinal);
                    foreach (var kv in bm) ownMap[kv.Key] = kv.Value != null ? SuffixS(kv.Value) : null;
                    ownMap.TryGetValue("DEFAULT", out ownDefault);
                }
                string? vStr = v as string;
                if (vStr != null && ownDefault != null && Shape(vStr) != Shape(ownDefault))
                    v = ownMap != null ? (object)ownMap : ownDefault;
            }
        }
        if (v != null) CacheRaw(w, v);
        return v;
    }

    void CacheRaw(string w, object? v)
    {
        if (rawCache.Count > 4096) rawCache.Clear();
        rawCache[w] = v;
    }

    bool Has(string w)
    {
        if (RawExact(w) != null) return true;
        if (w.Length > 1 && w == w.ToUpperInvariant() && w != w.ToLowerInvariant()) return false;
        if (!HasVowelLetter(w)) return false;
        if (w.Length < 2) return false;
        foreach (char c in w)
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '\'')) return false;
        return true;
    }

    static string Shape(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (char c in s)
        {
            if (c == Primary || c == Secondary) continue;
            if (Vowels.IndexOf(c) >= 0 || c == '\u1d4a') sb.Append('V');
            else if (c == 'z') sb.Append('s');
            else sb.Append(c);
        }
        return sb.ToString();
    }

    static string? SuffixS(string? st)
    {
        if (string.IsNullOrEmpty(st)) return null;
        char c = st![st.Length - 1];
        if ("ptkfθ".IndexOf(c) >= 0) return st + "s";
        if ("szʃʒʧʤ".IndexOf(c) >= 0) return st + "ᵻz";
        return st + "z";
    }

    static string? SuffixEd(string? st)
    {
        if (string.IsNullOrEmpty(st)) return null;
        char l = st![st.Length - 1];
        if ("pkfθʃsʧ".IndexOf(l) >= 0) return st + "t";
        if (l == 'd') return st + "ᵻd";
        if (l != 't') return st + "d";
        if (st.Length < 2) return st + "ɪd";
        return UsTaus.IndexOf(st[st.Length - 2]) >= 0 ? st.Substring(0, st.Length - 1) + "ɾᵻd" : st + "ᵻd";
    }

    static string? SuffixIng(string? st)
    {
        if (string.IsNullOrEmpty(st)) return null;
        return st!.Length > 1 && st[st.Length - 1] == 't' && UsTaus.IndexOf(st[st.Length - 2]) >= 0
            ? st.Substring(0, st.Length - 1) + "ɾɪŋ"
            : st + "ɪŋ";
    }

    static string? SymbolWord(string w) => w switch
    {
        "%" => "percent",
        "&" => "and",
        "+" => "plus",
        "@" => "at",
        _ => null,
    };

    static (string Unit, string Sub)? CurrencyUnits(string c) => c switch
    {
        "$" => ("dollar", "cent"),
        "£" => ("pound", "pence"),
        "€" => ("euro", "cent"),
        _ => null,
    };

    static bool IsAbbrev(string w) => w is
        "Adm" or "Ala" or "Apr" or "Ariz" or "Ark" or "Aug" or "Bros" or "Calif" or "Capt" or "Cmdr" or
        "Co" or "Col" or "Colo" or "Conn" or "Corp" or "Dec" or "Del" or "Dr" or "Feb" or "Fla" or
        "Ft" or "Ga" or "Gen" or "Gov" or "Ill" or "Inc" or "Ind" or "Jan" or "Jr" or "Jul" or
        "Jun" or "Kan" or "Kans" or "Ky" or "La" or "Lt" or "Ltd" or "Mar" or "Mass" or "Md" or
        "Messrs" or "Mfg" or "Mich" or "Minn" or "Miss" or "Mo" or "Mont" or "Mr" or "Mrs" or "Ms" or
        "Mt" or "Neb" or "Nebr" or "Nev" or "Nov" or "Oct" or "Okla" or "Ore" or "Pa" or "Ph" or
        "Prof" or "Rep" or "Rev" or "Sen" or "Sep" or "Sept" or "Sgt" or "Sr" or "St" or "Tenn" or
        "Va" or "Wash" or "Wis" or "co" or "vs" or "etc";

    static bool HasVowelLetter(string w)
    {
        foreach (char c in w)
            if (c is 'a' or 'e' or 'i' or 'o' or 'u' or 'y' or 'A' or 'E' or 'I' or 'O' or 'U' or 'Y') return true;
        return false;
    }

    static bool IsAlpha(string s)
    {
        if (s.Length == 0) return false;
        foreach (char c in s) if (!char.IsLetter(c)) return false;
        return true;
    }

    static bool IsAsciiAlpha(string s)
    {
        if (s.Length == 0) return false;
        foreach (char c in s) if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) return false;
        return true;
    }

    static bool IsDigits(string s)
    {
        if (s.Length == 0) return false;
        foreach (char c in s) if (c < '0' || c > '9') return false;
        return true;
    }

    static bool AllIn(string s, string set)
    {
        foreach (char c in s) if (set.IndexOf(c) < 0) return false;
        return true;
    }

    static string? ApplyStress(string? ps, double? stress)
    {
        if (stress == null || ps == null) return ps;
        double s = stress.Value;
        if (s < -1) return ps.Replace(Primary.ToString(), "").Replace(Secondary.ToString(), "");
        if (s == -1 || ((s == 0 || s == -0.5) && ps.IndexOf(Primary) >= 0))
            return ps.Replace(Secondary.ToString(), "").Replace(Primary, Secondary);
        bool hasS = ps.IndexOf(Primary) >= 0 || ps.IndexOf(Secondary) >= 0;
        bool hasV = false;
        foreach (char c in ps) if (Vowels.IndexOf(c) >= 0) { hasV = true; break; }
        if ((s == 0 || s == 0.5 || s == 1) && !hasS) return hasV ? Restress(Secondary + ps) : ps;
        if (s >= 1 && ps.IndexOf(Primary) < 0 && ps.IndexOf(Secondary) >= 0) return ps.Replace(Secondary, Primary);
        if (s > 1 && !hasS) return hasV ? Restress(Primary + ps) : ps;
        return ps;
    }

    static string Restress(string ps)
    {
        var items = new List<(double Key, int Idx, char Ch)>(ps.Length);
        for (int i = 0; i < ps.Length; i++) items.Add((i, i, ps[i]));
        for (int i = 0; i < ps.Length; i++)
        {
            if (Stresses.IndexOf(ps[i]) < 0) continue;
            int j = i;
            while (j < ps.Length && Vowels.IndexOf(ps[j]) < 0) j++;
            if (j < ps.Length) items[i] = (j - 0.5, i, ps[i]);
        }
        items.Sort((a, b) =>
        {
            int c = a.Key.CompareTo(b.Key);
            return c != 0 ? c : a.Idx.CompareTo(b.Idx);
        });
        var sb = new StringBuilder(ps.Length);
        foreach (var it in items) sb.Append(it.Ch);
        return sb.ToString();
    }

    static int StressWeight(string? ps)
    {
        if (string.IsNullOrEmpty(ps)) return 0;
        int w = 0;
        foreach (char c in ps!) w += Diphthongs.IndexOf(c) >= 0 ? 2 : 1;
        return w;
    }

    string? GetNnp(string word)
    {
        var sb = new StringBuilder();
        foreach (char c in word)
        {
            if (!char.IsLetter(c)) continue;
            var p = Get(char.ToUpperInvariant(c).ToString()) as string;
            if (p == null) return null;
            sb.Append(p);
        }
        string? s = ApplyStress(sb.ToString(), 0);
        if (s == null) return null;
        int k = s.LastIndexOf(Secondary);
        return k < 0 ? s : s.Substring(0, k) + Primary + s.Substring(k + 1);
    }

    string? LookupEntry(string word, double? stress, Context? ctx)
    {
        if (word == word.ToUpperInvariant() && RawExact(word) == null) word = word.ToLowerInvariant();
        object? entry = Get(word);
        string? ps = null;
        if (entry is string s) ps = s;
        else if (entry is Dictionary<string, string?> map)
        {
            if (word == word.ToUpperInvariant() && word.Length > 1 && map.TryGetValue("NOUN", out var nv) && nv == null)
                ps = null;
            else if (ctx != null && ctx.Value.FutureVowel == null && map.TryGetValue("None", out var noneV))
                ps = noneV;
            else map.TryGetValue("DEFAULT", out ps);
        }
        if (ps == null) return GetNnp(word);
        return ApplyStress(ps, stress);
    }

    bool IsKnown(string word)
    {
        if (Has(word) || SymbolWord(word) != null) return true;
        if (!IsAsciiAlpha(word)) return false;
        if (word.Length == 1) return true;
        if (word == word.ToUpperInvariant() && Has(word.ToLowerInvariant())) return true;
        string tail = word.Substring(1);
        return tail == tail.ToUpperInvariant();
    }

    string? StemS(string w, double? stress, Context? ctx)
    {
        if (w.Length < 3 || !w.EndsWith("s", StringComparison.Ordinal)) return null;
        string st;
        if (!w.EndsWith("ss", StringComparison.Ordinal) && IsKnown(w.Substring(0, w.Length - 1))) st = w.Substring(0, w.Length - 1);
        else if ((w.EndsWith("'s", StringComparison.Ordinal) || (w.Length > 4 && w.EndsWith("es", StringComparison.Ordinal) && !w.EndsWith("ies", StringComparison.Ordinal))) && IsKnown(w.Substring(0, w.Length - 2))) st = w.Substring(0, w.Length - 2);
        else if (w.Length > 4 && w.EndsWith("ies", StringComparison.Ordinal) && IsKnown(w.Substring(0, w.Length - 3) + "y")) st = w.Substring(0, w.Length - 3) + "y";
        else return null;
        return SuffixS(LookupEntry(st, stress, ctx));
    }

    string? StemEd(string w, double? stress, Context? ctx)
    {
        if (w.Length < 4 || !w.EndsWith("d", StringComparison.Ordinal)) return null;
        string st;
        if (!w.EndsWith("dd", StringComparison.Ordinal) && IsKnown(w.Substring(0, w.Length - 1))) st = w.Substring(0, w.Length - 1);
        else if (w.Length > 4 && w.EndsWith("ed", StringComparison.Ordinal) && !w.EndsWith("eed", StringComparison.Ordinal) && IsKnown(w.Substring(0, w.Length - 2))) st = w.Substring(0, w.Length - 2);
        else return null;
        return SuffixEd(LookupEntry(st, stress, ctx));
    }

    string? StemIng(string w, double? stress, Context? ctx)
    {
        if (w.Length < 5 || !w.EndsWith("ing", StringComparison.Ordinal)) return null;
        string st;
        if (w.Length > 5 && IsKnown(w.Substring(0, w.Length - 3))) st = w.Substring(0, w.Length - 3);
        else if (IsKnown(w.Substring(0, w.Length - 3) + "e")) st = w.Substring(0, w.Length - 3) + "e";
        else if (w.Length > 5 && IsDoubledIng(w) && IsKnown(w.Substring(0, w.Length - 4))) st = w.Substring(0, w.Length - 4);
        else return null;
        return SuffixIng(LookupEntry(st, stress, ctx));
    }

    static bool IsDoubledIng(string w)
    {
        if (w.EndsWith("cking", StringComparison.Ordinal)) return true;
        if (w.Length < 5) return false;
        char c = w[w.Length - 4];
        return c == w[w.Length - 5] && "bcdgklmnprstvxz".IndexOf(c) >= 0;
    }

    string? SpecialCase(string word, Context ctx)
    {
        string? sym = SymbolWord(word);
        if (sym != null) return LookupEntry(sym, null, ctx);
        string trimmed = word.Trim('.');
        if (trimmed.IndexOf('.') >= 0 && IsAlpha(word.Replace(".", "")))
        {
            var parts = word.Split('.');
            int maxLen = 0;
            foreach (var p in parts) if (p.Length > maxLen) maxLen = p.Length;
            if (maxLen < 3) return GetNnp(word);
        }
        if (word is "a" or "A") return ctx.NextIsWord ? "ɐ" : "ˈA";
        if (word is "am" or "Am" or "AM") return ctx.FutureVowel == null || word != "am" ? LookupWord("am") : "ɐm";
        if (word is "an" or "An" or "AN") return "ɐn";
        if (word == "I") return Secondary + "I";
        if (word is "to" or "To") return ctx.FutureVowel == null ? LookupWord("to") : ctx.FutureVowel == true ? "tʊ" : "tə";
        if (word is "in" or "In" or "IN") return (ctx.FutureVowel == null ? Primary.ToString() : "") + "ɪn";
        if (word is "the" or "The" or "THE") return ctx.FutureVowel == true ? "ði" : "ðə";
        if (string.Equals(word, "vs", StringComparison.OrdinalIgnoreCase) || string.Equals(word, "vs.", StringComparison.OrdinalIgnoreCase))
            return LookupEntry("versus", null, ctx);
        if (word is "used" or "Used" or "USED") return LookupWord("used");
        return null;
    }

    string? GetWord(string word, double? stress, Context ctx)
    {
        string? sc = SpecialCase(word, ctx);
        if (sc != null) return sc;
        string wl = word.ToLowerInvariant();
        if (word.Length > 1 && IsAlpha(word.Replace("'", "")) && word != wl && RawExact(word) == null
            && (word == word.ToUpperInvariant() || word.Substring(1) == word.Substring(1).ToLowerInvariant())
            && (Has(wl) || StemS(wl, stress, ctx) != null || StemEd(wl, stress, ctx) != null || StemIng(wl, stress, ctx) != null))
            word = wl;
        if (IsKnown(word)) return LookupEntry(word, stress, ctx);
        if (word.EndsWith("s'", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 2) + "'s"))
            return LookupEntry(word.Substring(0, word.Length - 2) + "'s", stress, ctx);
        if (word.EndsWith("'", StringComparison.Ordinal) && IsKnown(word.Substring(0, word.Length - 1)))
            return LookupEntry(word.Substring(0, word.Length - 1), stress, ctx);
        return StemS(word, stress, ctx) ?? StemEd(word, stress, ctx) ?? StemIng(word, stress ?? 0.5, ctx);
    }

    static bool IsNumber(string word, bool isHead)
    {
        bool hasDigit = false;
        foreach (char c in word) if (c >= '0' && c <= '9') { hasDigit = true; break; }
        if (!hasDigit) return false;
        string[] suffixes = { "ing", "'d", "ed", "'s", "st", "nd", "rd", "th", "s" };
        foreach (var s in suffixes)
            if (word.EndsWith(s, StringComparison.Ordinal)) { word = word.Substring(0, word.Length - s.Length); break; }
        for (int i = 0; i < word.Length; i++)
        {
            char c = word[i];
            if ((c >= '0' && c <= '9') || c == ',' || c == '.' || (isHead && i == 0 && c == '-')) continue;
            return false;
        }
        return true;
    }

    string? GetNumber(string word, string? currency, bool isHead)
    {
        int sufStart = word.Length;
        while (sufStart > 0 && ((word[sufStart - 1] >= 'a' && word[sufStart - 1] <= 'z') || word[sufStart - 1] == '\'')) sufStart--;
        string? suffix = sufStart < word.Length ? word.Substring(sufStart) : null;
        if (suffix != null) word = word.Substring(0, sufStart);

        var res = new List<string>();
        bool AppendWords(string phrase)
        {
            int i = 0;
            while (i < phrase.Length)
            {
                while (i < phrase.Length && !((phrase[i] >= 'a' && phrase[i] <= 'z'))) i++;
                if (i >= phrase.Length) break;
                int s = i;
                while (i < phrase.Length && phrase[i] >= 'a' && phrase[i] <= 'z') i++;
                string w = phrase.Substring(s, i - s);
                if (w == "and") continue;
                string? p = LookupEntry(w, w == "point" ? -2 : null, null);
                if (p == null) return false;
                res.Add(p);
            }
            return true;
        }
        bool AppendDigits(string digits)
        {
            foreach (char d in digits)
                if (!AppendWords(NumberWords.Cardinal(d - '0'))) return false;
            return true;
        }

        if (word.StartsWith("-", StringComparison.Ordinal))
        {
            string? m = LookupEntry("minus", null, null);
            if (m == null) return null;
            res.Add(m);
            word = word.Substring(1);
        }

        bool isOrd = suffix != null && Array.IndexOf(ordinals, suffix) >= 0;
        var curUnits = currency != null ? CurrencyUnits(currency) : null;
        if (IsDigits(word) && isOrd)
        {
            if (!AppendWords(NumberWords.Ordinal(decimal.Parse(word, CultureInfo.InvariantCulture)))) return null;
        }
        else if (res.Count == 0 && word.Length == 4 && curUnits == null && IsDigits(word))
        {
            if (!AppendWords(NumberWords.Year(decimal.Parse(word, CultureInfo.InvariantCulture)))) return null;
        }
        else if (!isHead && word.IndexOf('.') < 0)
        {
            string num = word.Replace(",", "");
            if (num[0] == '0' || num.Length > 3)
            {
                if (!AppendDigits(num)) return null;
            }
            else if (num.Length == 3 && !num.EndsWith("00", StringComparison.Ordinal))
            {
                if (!AppendWords(NumberWords.Cardinal(num[0] - '0'))) return null;
                if (num[1] == '0')
                {
                    string? oh = LookupEntry("O", -2, null);
                    if (oh == null) return null;
                    res.Add(oh);
                    if (!AppendWords(NumberWords.Cardinal(num[2] - '0'))) return null;
                }
                else if (!AppendWords(NumberWords.Cardinal(decimal.Parse(num.Substring(1), CultureInfo.InvariantCulture)))) return null;
            }
            else if (!AppendWords(NumberWords.Cardinal(decimal.Parse(num, CultureInfo.InvariantCulture)))) return null;
        }
        else if (CountChar(word, '.') > 1 || !isHead)
        {
            foreach (var part in word.Replace(",", "").Split('.'))
            {
                if (part.Length == 0) continue;
                bool spell = part[0] == '0';
                if (!spell && part.Length != 2)
                {
                    for (int i = 1; i < part.Length; i++) if (part[i] != '0') { spell = true; break; }
                }
                if (spell)
                {
                    if (!AppendDigits(part)) return null;
                }
                else if (!AppendWords(NumberWords.Cardinal(decimal.Parse(part, CultureInfo.InvariantCulture)))) return null;
            }
        }
        else if (curUnits != null && (word.IndexOf('.') < 0 || word.Split('.')[1].Length < 3))
        {
            var parts = word.Replace(",", "").Split('.');
            var pairs = new List<(long Num, string Unit)>();
            for (int i = 0; i < Math.Min(parts.Length, 2); i++)
            {
                long val = parts[i].Length == 0 ? 0 : long.Parse(parts[i], CultureInfo.InvariantCulture);
                pairs.Add((val, i == 0 ? curUnits.Value.Unit : curUnits.Value.Sub));
            }
            if (pairs.Count > 1)
            {
                if (pairs[1].Num == 0) pairs.RemoveAt(1);
                else if (pairs[0].Num == 0) pairs.RemoveAt(0);
            }
            for (int i = 0; i < pairs.Count; i++)
            {
                if (i > 0)
                {
                    string? andP = LookupEntry("and", null, null);
                    if (andP == null) return null;
                    res.Add(andP);
                }
                if (!AppendWords(NumberWords.Cardinal(pairs[i].Num))) return null;
                string? unitP = Math.Abs(pairs[i].Num) != 1 && pairs[i].Unit != "pence"
                    ? StemS(pairs[i].Unit + "s", null, null)
                    : LookupEntry(pairs[i].Unit, null, null);
                if (unitP == null) return null;
                res.Add(unitP);
            }
        }
        else if (word.IndexOf('.') < 0)
        {
            decimal num = decimal.Parse(word.Replace(",", ""), CultureInfo.InvariantCulture);
            if (!AppendWords(isOrd ? NumberWords.Ordinal(num) : NumberWords.Cardinal(num))) return null;
        }
        else
        {
            string w = word.Replace(",", "");
            if (w[0] == '.')
            {
                if (!AppendWords("point")) return null;
                if (!AppendDigits(w.Substring(1))) return null;
            }
            else if (!AppendWords(NumberWords.Decimal(w))) return null;
        }
        if (res.Count == 0) return null;
        string ps = string.Join(" ", res);
        return suffix switch
        {
            "s" or "'s" => SuffixS(ps),
            "ed" or "'d" => SuffixEd(ps),
            "ing" => SuffixIng(ps),
            _ => ps,
        };
    }

    static int CountChar(string s, char ch)
    {
        int n = 0;
        foreach (char c in s) if (c == ch) n++;
        return n;
    }

    string? LookupLexicon(string text, bool isHead, string? currency, Context ctx)
    {
        string w = text.Replace('\u2018', '\'').Replace('\u2019', '\'').Normalize(NormalizationForm.FormKC);
        double? stress = w == w.ToLowerInvariant() ? null : w == w.ToUpperInvariant() ? 2 : 0.5;
        string? ps = GetWord(w, stress, ctx);
        if (ps != null)
        {
            var cur = currency != null ? CurrencyUnits(currency) : null;
            if (cur != null) return ps + " " + StemS(cur.Value.Unit + "s", null, null);
            return ps;
        }
        if (IsNumber(w, isHead)) return GetNumber(w, currency, isHead);
        return null;
    }

    static string NormalizeSpaces(string text)
    {
        var sb = new StringBuilder(text.Length);
        bool inWs = true;
        foreach (char c in text)
        {
            if (char.IsWhiteSpace(c))
            {
                if (!inWs) { sb.Append(' '); inWs = true; }
            }
            else
            {
                sb.Append(c);
                inWs = false;
            }
        }
        if (sb.Length > 0 && sb[sb.Length - 1] == ' ') sb.Length--;
        return sb.ToString();
    }

    static List<Tok> Tokenize(string text)
    {
        var toks = new List<Tok>();
        bool quoteOpen = false;
        void AddPunct(string t, string ps) => toks.Add(new Tok { IsPunct = true, Text = t, Phonemes = ps });
        string Quote(bool open) { quoteOpen = open; return open ? "“" : "”"; }

        int at = 0;
        while (at < text.Length)
        {
            while (at < text.Length && char.IsWhiteSpace(text[at])) at++;
            if (at >= text.Length) break;
            int start = at;
            while (at < text.Length && !char.IsWhiteSpace(text[at])) at++;
            string c = text.Substring(start, at - start);
            int wsStart = at;
            while (at < text.Length && char.IsWhiteSpace(text[at])) at++;
            string ws = at > wsStart ? " " : "";

            while (c.Length > 0 && PreChars.IndexOf(c[0]) >= 0)
            {
                string ch = c.Substring(0, 1);
                if (CurrencyUnits(ch) != null)
                    toks.Add(new Tok { IsPunct = true, Text = ch, Phonemes = "", Currency = ch });
                else if (ch == "\"")
                {
                    bool closing = quoteOpen && c.Length >= 1 && IsOnlyNonWordAfterFirst(c);
                    AddPunct(ch, Quote(!closing));
                }
                else if (ch is "“" or "‘") AddPunct(ch, Quote(true));
                else if (ch is "(" or "[" or "{") AddPunct(ch, "(");
                else AddPunct(ch, "");
                c = c.Substring(1);
            }

            var tail = new List<(string Text, string? Ps)>();
            while (c.Length > 0 && PostChars.IndexOf(c[c.Length - 1]) >= 0)
            {
                char l = c[c.Length - 1];
                string stem = c.Substring(0, c.Length - 1);
                if (l == '.' && (IsDottedInitialism(stem) || (stem.Length == 1 && char.IsLetter(stem[0])) || IsAbbrev(stem)))
                    break;
                if (l == '.' && c.EndsWith("...", StringComparison.Ordinal))
                {
                    tail.Insert(0, ("...", "..."));
                    c = c.Substring(0, c.Length - 3);
                    continue;
                }
                string ls = l.ToString();
                string? ps = l is '"' or '”' ? null : l is ')' or ']' or '}' ? ")" : Puncts.IndexOf(l) >= 0 ? ls : "";
                tail.Insert(0, (ls, ps));
                c = stem;
            }

            int pos = 0;
            while (pos < c.Length)
            {
                int nextDelim = pos;
                while (nextDelim < c.Length)
                {
                    char ch = c[nextDelim];
                    if (ch is '—' or '–' or '…') break;
                    if (ch == '-' && nextDelim + 1 < c.Length && c[nextDelim + 1] == '-') break;
                    nextDelim++;
                }
                if (nextDelim > pos)
                {
                    string piece = c.Substring(pos, nextDelim - pos);
                    if (piece == "-")
                    {
                        AddPunct("-", "—");
                    }
                    else
                    {
                        var subs = SplitSubtokens(piece);
                        Tok g;
                        if (toks.Count > 0 && !toks[toks.Count - 1].IsPunct && toks[toks.Count - 1].Whitespace.Length == 0)
                            g = toks[toks.Count - 1];
                        else
                        {
                            g = new Tok();
                            toks.Add(g);
                        }
                        g.Subs.AddRange(subs);
                    }
                }
                if (nextDelim < c.Length)
                {
                    if (c[nextDelim] == '-' && nextDelim + 1 < c.Length && c[nextDelim + 1] == '-')
                    {
                        AddPunct("--", "—");
                        pos = nextDelim + 2;
                    }
                    else
                    {
                        char ch = c[nextDelim];
                        AddPunct(ch.ToString(), ch == '…' ? "…" : "—");
                        pos = nextDelim + 1;
                    }
                }
                else break;
            }

            foreach (var (tt, tp) in tail) AddPunct(tt, tp ?? Quote(false));
            if (ws.Length > 0 && toks.Count > 0) toks[toks.Count - 1].Whitespace = ws;
        }

        for (int i = 0; i < toks.Count; i++)
        {
            if (!toks[i].IsPunct || toks[i].Currency == null) continue;
            int j = i + 1;
            while (j + 1 < toks.Count && IsCurrencyNumberTok(toks[j + 1])) j++;
            if (j < toks.Count && IsCurrencyNumberTok(toks[j])) toks[j].Currency = toks[i].Currency;
        }
        return toks;
    }

    static bool IsOnlyNonWordAfterFirst(string s)
    {
        for (int i = 1; i < s.Length; i++)
            if (char.IsLetterOrDigit(s[i])) return false;
        return true;
    }

    static bool IsDottedInitialism(string s)
    {
        var parts = s.Split('.');
        if (parts.Length < 2) return false;
        foreach (var p in parts)
            if (p.Length < 1 || p.Length > 2 || !IsAsciiAlpha(p)) return false;
        return true;
    }

    static bool IsCurrencyNumberTok(Tok t)
    {
        if (t.IsPunct || t.Subs.Count == 0) return false;
        foreach (char ch in t.Subs[0]) if (ch >= '0' && ch <= '9') return true;
        string joined = string.Concat(t.Subs).ToLowerInvariant();
        return joined is "hundred" or "thousand" or "million" or "billion" or "trillion";
    }

    static List<string> SplitSubtokens(string s)
    {
        var outList = new List<string>();
        int i = 0;
        while (i < s.Length)
        {
            char c = s[i];
            if (c is '\'' or '‘' or '’')
            {
                int j = i;
                while (j < s.Length && s[j] is '\'' or '‘' or '’') j++;
                outList.Add(s.Substring(i, j - i));
                i = j;
                continue;
            }
            if (c is >= '0' and <= '9' || (c == '-' && i + 1 < s.Length && s[i + 1] is >= '0' and <= '9'))
            {
                int j = c == '-' ? i + 1 : i;
                while (j < s.Length && (s[j] is >= '0' and <= '9' || ((s[j] == ',' || s[j] == '.') && j + 1 < s.Length && s[j + 1] is >= '0' and <= '9'))) j++;
                outList.Add(s.Substring(i, j - i));
                i = j;
                continue;
            }
            if (char.IsLetter(c))
            {
                if (char.IsUpper(c) && i + 2 < s.Length && char.IsUpper(s[i + 1]) && char.IsLower(s[i + 2]))
                {
                    outList.Add(s.Substring(i, 1));
                    i++;
                    continue;
                }
                int j = i + 1;
                while (j < s.Length)
                {
                    if (char.IsLetter(s[j]))
                    {
                        if (char.IsLower(s[j - 1]) && char.IsUpper(s[j])) break;
                        j++;
                    }
                    else if (s[j] is '\'' or '‘' or '’' && j + 1 < s.Length && char.IsLetter(s[j + 1]))
                    {
                        j += 2;
                    }
                    else break;
                }
                outList.Add(s.Substring(i, j - i));
                i = j;
                continue;
            }
            if (c is '-' or '_')
            {
                int j = i;
                while (j < s.Length && s[j] is '-' or '_') j++;
                outList.Add(s.Substring(i, j - i));
                i = j;
                continue;
            }
            outList.Add(s.Substring(i, 1));
            i++;
        }
        return outList;
    }

    static Context NextContext(Context ctx, string? ps, string text)
    {
        bool? fv = ctx.FutureVowel;
        if (!string.IsNullOrEmpty(ps))
        {
            foreach (char c in ps!)
            {
                bool v = Vowels.IndexOf(c) >= 0;
                bool cons = Consonants.IndexOf(c) >= 0;
                bool p = NonQuotePuncts.IndexOf(c) >= 0;
                if (!v && !cons && !p) continue;
                fv = p ? null : v;
                break;
            }
        }
        return new Context { FutureVowel = fv, FutureTo = text is "to" or "To", NextIsWord = false };
    }

    static string ResolveGroup(List<string> subs, string?[] ps)
    {
        string text = string.Concat(subs);
        bool hasLetter = false, hasDigit = false, hasOther = false;
        foreach (char c in text)
        {
            if (SubtokenJunks.IndexOf(c) >= 0) continue;
            if (char.IsLetter(c)) hasLetter = true;
            else if (c is >= '0' and <= '9') hasDigit = true;
            else hasOther = true;
        }
        int kinds = (hasLetter ? 1 : 0) + (hasDigit ? 1 : 0) + (hasOther ? 1 : 0);
        bool prespace = text.IndexOf('/') >= 0 || kinds > 1;
        if (!prespace)
        {
            var idx = new List<(int HasPri, int Weight, int Index)>();
            for (int i = 0; i < ps.Length; i++)
            {
                if (!string.IsNullOrEmpty(ps[i]))
                    idx.Add((ps[i]!.IndexOf(Primary) >= 0 ? 1 : 0, StressWeight(ps[i]), i));
            }
            if (idx.Count == 2 && subs[idx[0].Index].Length == 1)
                ps[idx[1].Index] = ApplyStress(ps[idx[1].Index], -0.5);
            else if (idx.Count >= 2)
            {
                int priCount = 0;
                foreach (var it in idx) priCount += it.HasPri;
                if (priCount > (idx.Count + 1) / 2)
                {
                    idx.Sort((a, b) =>
                    {
                        int c = a.HasPri.CompareTo(b.HasPri);
                        if (c != 0) return c;
                        c = a.Weight.CompareTo(b.Weight);
                        return c != 0 ? c : a.Index.CompareTo(b.Index);
                    });
                    for (int k = 0; k < idx.Count / 2; k++)
                        ps[idx[k].Index] = ApplyStress(ps[idx[k].Index], -0.5);
                }
            }
        }
        var sb = new StringBuilder();
        for (int i = 0; i < ps.Length; i++)
        {
            string? p = ps[i];
            if (i > 0 && prespace && sb.Length > 0 && !char.IsWhiteSpace(sb[sb.Length - 1]) && !string.IsNullOrEmpty(p))
                sb.Append(' ');
            sb.Append(p ?? "");
        }
        return sb.ToString();
    }
}

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

using NoAutoStaticsCleanup = Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanupAttribute;

namespace Needle
{

public static class ChotuVoice
{
    public const int Dim = ChotuModel.VoiceDim;

#if NEEDLE_SOURCE_HOST
    [NoAutoStaticsCleanup]
#endif
    public static readonly IReadOnlyList<string> BuiltIn = new[] { "af_heart", "af_bella", "af_nicole", "am_adam", "am_fenrir", "am_michael", "bf_emma", "bm_lewis" };

    public static float[] Load(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 1);
        long length = stream.Length;
        if (length != Dim * sizeof(float)) throw VoiceSize(path, length);
        var voice = new float[Dim];
        var bytes = MemoryMarshal.AsBytes(voice.AsSpan());
        int offset = 0;
        while (offset < bytes.Length)
        {
            int read = stream.Read(bytes.Slice(offset));
            if (read == 0) throw VoiceSize(path, offset);
            offset += read;
        }
        Span<byte> extra = stackalloc byte[1];
        if (stream.Read(extra) != 0) throw VoiceSize(path, Math.Max(stream.Length, bytes.Length + 1L));
        return voice;
    }

    static InvalidDataException VoiceSize(string path, long length) =>
        new($"{path} has {length} bytes; a Chotu voice is {Dim} float32 values ({Dim * sizeof(float)} bytes)");

    public static float[] Blend(ReadOnlySpan<float> a, ReadOnlySpan<float> b, float t)
    {
        if (a.Length != Dim || b.Length != Dim) throw new ArgumentException($"voices have {Dim} values");
        var voice = new float[Dim];
        for (var i = 0; i < Dim; i++) voice[i] = (1f - t) * a[i] + t * b[i];
        return voice;
    }

    public static bool IsBritish(string name) => name.StartsWith("b", StringComparison.Ordinal);

    public static float[] Parse(string spec, string voicesDirectory, out bool british)
    {
        var parts = spec.Split(new[] { ',', '+' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0) throw new ArgumentException("empty voice");
        var voice = new float[Dim];
        Span<double> wideVoice = stackalloc double[Dim];
        wideVoice.Clear();
        var total = 0f;
        var britishWeight = 0f;
        var wideTotal = 0d;
        var wideBritishWeight = 0d;
        foreach (var part in parts)
        {
            var colon = part.IndexOf(':');
            var name = (colon < 0 ? part : part.Substring(0, colon)).Trim();
            var weight = colon < 0 ? 1f : float.Parse(part.Substring(colon + 1), CultureInfo.InvariantCulture);
            if (weight < 0) throw new ArgumentException($"voice weight for {name} is negative");
            var path = File.Exists(name) ? name : Path.Combine(voicesDirectory, name + ".bin");
            if (!File.Exists(path)) throw new FileNotFoundException($"voice {name} not found; built-in voices are {string.Join(", ", BuiltIn)}", path);
            var v = Load(path);
            for (var i = 0; i < Dim; i++) voice[i] += weight * v[i];
            for (var i = 0; i < Dim; i++) wideVoice[i] += (double)weight * v[i];
            total += weight;
            wideTotal += weight;
            if (IsBritish(Path.GetFileNameWithoutExtension(name)))
            {
                britishWeight += weight;
                wideBritishWeight += weight;
            }
        }
        if (total <= 0) throw new ArgumentException("voice weights sum to zero");
        var needsWide = !float.IsFinite(total);
        for (var i = 0; i < Dim; i++)
        {
            voice[i] /= total;
            needsWide |= !float.IsFinite(voice[i]);
        }
        british = britishWeight * 2 > total;
        if (!needsWide || !double.IsFinite(wideTotal) || wideTotal <= 0) return voice;
        for (var i = 0; i < Dim; i++)
            if (!double.IsFinite(wideVoice[i])) return voice;
        for (var i = 0; i < Dim; i++) voice[i] = (float)(wideVoice[i] / wideTotal);
        british = wideBritishWeight * 2 > wideTotal;
        return voice;
    }
}

public sealed class PhonemeVocabulary
{
    readonly Dictionary<int, int> ids = new();

    public PhonemeVocabulary(string vocabJsonPath)
    {
        var root = JsonValue.Parse(File.ReadAllText(vocabJsonPath, Encoding.UTF8).AsSpan());
        if (root.Kind != JsonKind.Object) throw new InvalidDataException($"{vocabJsonPath} is not a JSON object");
        foreach (var member in root.Members)
        {
            var key = member.Key;
            var cp = char.ConvertToUtf32(key, 0);
            if (char.ConvertFromUtf32(cp).Length != key.Length) throw new InvalidDataException($"vocab entry '{key}' is not one character");
            ids[cp] = int.Parse(member.Value.Text, CultureInfo.InvariantCulture);
        }
    }

    public int Count => ids.Count;

    public int Encode(string phonemes, List<int> output)
    {
        var added = 0;
        for (var i = 0; i < phonemes.Length; i++)
        {
            var cp = char.IsSurrogatePair(phonemes, i) ? char.ConvertToUtf32(phonemes, i) : phonemes[i];
            if (cp > 0xffff) i++;
            if (!ids.TryGetValue(cp, out var id)) continue;
            output.Add(id);
            added++;
        }
        return added;
    }
}

public sealed class TextToSpeech : IDisposable
{
    public const string ModelFile = "chotu_tts_v0_3_fp32.onnx";
    public const int Bos = 0;
    public const int Eos = 0;

    readonly ChotuModel model;
    readonly string lexiconDirectory;
    readonly string voicesDirectory;
    EnglishG2P? american;
    EnglishG2P? british;

    public PhonemeVocabulary Vocabulary { get; }
    public ChotuModel Model => model;
    public int ChunkSize { get; set; } = 8;
    public int Lookahead { get; set; } = 8;
    public UnknownWords UnknownWords { get; set; } = UnknownWords.Spell;
    public int SampleRate => ChotuModel.SampleRate;

    public TextToSpeech(string modelDirectory, string? lexiconDirectory = null)
    {
        var onnx = Path.Combine(modelDirectory, ModelFile);
        if (!File.Exists(onnx)) throw new FileNotFoundException($"missing {onnx}; download KingNish/Chotu-TTS-v0.3 (tools/fetch.sh puts it in ref/chotu)", onnx);
        this.lexiconDirectory = lexiconDirectory ?? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(modelDirectory).TrimEnd(Path.DirectorySeparatorChar)) ?? ".", "misaki");
        voicesDirectory = Path.Combine(modelDirectory, "voices");
        Vocabulary = new PhonemeVocabulary(Path.Combine(modelDirectory, "vocab.json"));
        model = ChotuModel.Load(onnx);
    }

    public EnglishG2P G2P(bool britishEnglish)
    {
        var unknown = UnknownWords;
        if (britishEnglish) return british = (british ?? Lexicon("gb", true, unknown)).WithUnknownWords(unknown);
        return american = (american ?? Lexicon("us", false, unknown)).WithUnknownWords(unknown);
    }

    EnglishG2P Lexicon(string prefix, bool gb, UnknownWords unknown)
    {
        var gold = Path.Combine(lexiconDirectory, prefix + "_gold.json");
        var silver = Path.Combine(lexiconDirectory, prefix + "_silver.json");
        if (!File.Exists(gold) || !File.Exists(silver))
            throw new FileNotFoundException($"missing the misaki lexicon {prefix}_gold.json and {prefix}_silver.json in {lexiconDirectory} (tools/fetch.sh puts them in ref/misaki)", gold);
        return new EnglishG2P(gold, silver, gb, unknown);
    }

    public float[] Voice(string spec, out bool britishEnglish) => ChotuVoice.Parse(spec, voicesDirectory, out britishEnglish);

    public string Phonemize(string text, bool britishEnglish = false) => G2P(britishEnglish).Phonemize(text);

    public int[] PhonemeIds(string phonemes)
    {
        var list = new List<int>(phonemes.Length + 2) { Bos };
        Vocabulary.Encode(phonemes, list);
        list.Add(Eos);
        return list.ToArray();
    }

    public float[] Speak(string text, string voice = "af_heart")
    {
        var style = Voice(voice, out var gb);
        return SpeakPhonemes(Phonemize(text, gb), style);
    }

    public float[] SpeakPhonemes(string phonemes, ReadOnlySpan<float> voice)
    {
        var ids = PhonemeIds(phonemes);
        using var stream = new ChotuStream(model, voice, Math.Max(ChunkSize + Lookahead, 1));
        return Run(stream, ids, ChunkSize, Lookahead);
    }

    internal static float[] Run(ChotuStream stream, int[] ids, int chunk, int lookahead)
    {
        var output = new List<float>(ids.Length * 2000);
        var buffer = new float[ChotuStream.MaxSamples(chunk)];
        var pos = 0;
        while (pos < ids.Length)
        {
            var commit = Math.Min(chunk, ids.Length - pos);
            var end = Math.Min(ids.Length, pos + commit + lookahead);
            var n = stream.Step(new ReadOnlySpan<int>(ids, pos, end - pos), commit, buffer);
            for (var i = 0; i < n; i++) output.Add(buffer[i]);
            pos += commit;
        }
        return output.ToArray();
    }

    public SpeakStream Stream(string voice = "af_heart")
    {
        var style = Voice(voice, out var gb);
        return new SpeakStream(this, style, gb);
    }

    public SpeakStream Stream(ReadOnlySpan<float> voice, bool britishEnglish = false) => new(this, voice, britishEnglish);

    public void Dispose() => model.Dispose();
}

public delegate void AudioSink(ReadOnlySpan<float> samples);

public sealed class SpeakStream : IDisposable
{
    readonly TextToSpeech tts;
    readonly ChotuStream stream;
    readonly EnglishG2P g2p;
    readonly List<int> ids = new();
    readonly StringBuilder text = new();
    readonly float[] buffer;
    readonly int[] window;
    readonly int chunk;
    readonly int lookahead;
    readonly int space;
    int? lastPhoneme;
    bool finished;
    const int LongClause = 160;
    static readonly string[] Abbreviations = { "mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "prof", "inc", "ltd", "co", "no", "fig", "approx" };

    internal SpeakStream(TextToSpeech tts, ReadOnlySpan<float> voice, bool britishEnglish)
    {
        this.tts = tts;
        chunk = Math.Max(1, tts.ChunkSize);
        lookahead = Math.Max(0, tts.Lookahead);
        var maxTokens = chunk + lookahead;
        if (maxTokens < 1) throw new ArgumentOutOfRangeException(nameof(maxTokens));
        if (voice.Length != ChotuVoice.Dim) throw new ArgumentException($"a voice has {ChotuVoice.Dim} values, got {voice.Length}");
        g2p = tts.G2P(britishEnglish);
        buffer = new float[ChotuStream.MaxSamples(chunk)];
        window = new int[maxTokens];
        var probe = new List<int>(1);
        tts.Vocabulary.Encode(" ", probe);
        space = probe.Count == 1 ? probe[0] : -1;
        ids.Add(TextToSpeech.Bos);
        stream = new ChotuStream(tts.Model, voice, maxTokens);
    }

    public long SamplesWritten { get; private set; }

    public void Push(string fragment, AudioSink sink)
    {
        if (finished) throw new InvalidOperationException("the stream is finished; start a new one");
        if (fragment.Length == 0) return;
        text.Append(fragment);
        var cut = ClauseEnd();
        if (cut <= 0) return;
        PhonemizeBuffered(cut);
        Drain(sink, false);
    }

    public void PushPhonemes(ReadOnlySpan<int> phonemeIds, AudioSink sink)
    {
        if (finished) throw new InvalidOperationException("the stream is finished; start a new one");
        foreach (var id in phonemeIds) ids.Add(id);
        if (!phonemeIds.IsEmpty) lastPhoneme = phonemeIds[phonemeIds.Length - 1];
        Drain(sink, false);
    }

    public void Finish(AudioSink sink)
    {
        if (finished) return;
        PhonemizeBuffered(text.Length);
        ids.Add(TextToSpeech.Eos);
        finished = true;
        Drain(sink, true);
    }

    int ClauseEnd()
    {
        for (var i = text.Length - 2; i >= 0; i--)
        {
            var c = text[i];
            if (c == '\n') return i + 1;
            if (!char.IsWhiteSpace(text[i + 1])) continue;
            if (c == '!' || c == '?' || c == ';' || c == ':' || c == ',') return i + 1;
            if (c == '.' && !Abbreviation(i)) return i + 1;
        }
        if (text.Length < LongClause) return 0;
        for (var i = text.Length - 1; i > 0; i--)
            if (char.IsWhiteSpace(text[i])) return i;
        return 0;
    }

    bool Abbreviation(int dot)
    {
        var start = dot;
        while (start > 0 && char.IsLetter(text[start - 1])) start--;
        if (start == dot) return false;
        var word = text.ToString(start, dot - start);
        if (word.Length == 1) return true;
        foreach (var a in Abbreviations)
            if (string.Equals(a, word, StringComparison.OrdinalIgnoreCase)) return true;
        return false;
    }

    void PhonemizeBuffered(int length)
    {
        var piece = text.ToString(0, length);
        text.Remove(0, length);
        if (piece.Trim().Length == 0) return;
        var phonemes = g2p.Phonemize(piece);
        if (phonemes.Length == 0) return;
        bool separator = space >= 0 && lastPhoneme.HasValue && lastPhoneme.Value != space && !char.IsPunctuation(phonemes[0]);
        if (separator) ids.Add(space);
        if (tts.Vocabulary.Encode(phonemes, ids) == 0)
        {
            if (separator) ids.RemoveAt(ids.Count - 1);
            return;
        }
        lastPhoneme = ids[ids.Count - 1];
    }

    void Drain(AudioSink sink, bool force)
    {
        var at = 0;
        while (ids.Count - at >= (force ? 1 : chunk + lookahead))
        {
            var commit = Math.Min(chunk, ids.Count - at);
            var take = Math.Min(ids.Count - at, commit + lookahead);
            for (var i = 0; i < take; i++) window[i] = ids[at + i];
            var n = stream.Step(new ReadOnlySpan<int>(window, 0, take), commit, buffer);
            SamplesWritten += n;
            sink(new ReadOnlySpan<float>(buffer, 0, n));
            at += commit;
        }
        if (at > 0) ids.RemoveRange(0, at);
    }

    public void Dispose() => stream.Dispose();
}
}

namespace Unity.Scripting.LifecycleManagement
{
    [System.AttributeUsage(System.AttributeTargets.Field | System.AttributeTargets.Property)]
    file sealed class NoAutoStaticsCleanupAttribute : System.Attribute
    {
    }
}

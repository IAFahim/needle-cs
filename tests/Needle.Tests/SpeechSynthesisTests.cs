using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Xunit;
using Xunit.Abstractions;

namespace Needle.Tests;

internal static class SpeechAssets
{
    public static string Chotu => Path.Combine(Assets.Root, "ref/chotu");
    public static string Lexicon => Path.Combine(Assets.Root, "ref/misaki");
    public static string Golden => Path.Combine(Assets.Root, "ref/golden/tts");
    public static string ModelPath => Path.Combine(Chotu, TextToSpeech.ModelFile);

    public static void Require()
    {
        if (!File.Exists(ModelPath) || !File.Exists(Path.Combine(Lexicon, "us_gold.json")))
            throw new InvalidOperationException("missing ref/chotu or ref/misaki; run tools/fetch.sh");
        if (!File.Exists(Path.Combine(Golden, "golden.json")))
            throw new InvalidOperationException("missing ref/golden/tts; generate it with: pip install numpy onnxruntime && python3 tools/golden_tts.py");
    }

    static readonly Lazy<ChotuModel> Shared = new(() =>
    {
        Require();
        return ChotuModel.Load(ModelPath);
    });

    public static ChotuModel Model => Shared.Value;

    public static float[] ReadFloats(string path)
    {
        var bytes = File.ReadAllBytes(path);
        var floats = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length);
        return floats;
    }

    public sealed record Case(int Index, int[] Ids, float[] Voice, int Chunk, int Lookahead, int[] Steps, float[] Audio, string VoiceName, string? Blend);

    public static IEnumerable<Case> Cases()
    {
        Require();
        for (var i = 0; ; i++)
        {
            var dir = Path.Combine(Golden, $"case{i}");
            if (!Directory.Exists(dir)) yield break;
            using var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
            var root = meta.RootElement;
            yield return new Case(i,
                root.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
                ReadFloats(Path.Combine(dir, "voice.f32")),
                root.GetProperty("chunk").GetInt32(),
                root.GetProperty("lookahead").GetInt32(),
                root.GetProperty("step_samples").EnumerateArray().Select(e => e.GetInt32()).ToArray(),
                ReadFloats(Path.Combine(dir, "audio.f32")),
                root.GetProperty("voice").GetString()!,
                root.GetProperty("blend").ValueKind == JsonValueKind.Null ? null : root.GetProperty("blend").GetString());
        }
    }

    public static (float[] Audio, List<int> Steps) Run(ChotuStream stream, Case c)
    {
        var audio = new List<float>();
        var steps = new List<int>();
        var buffer = new float[ChotuStream.MaxSamples(c.Chunk)];
        for (var pos = 0; pos < c.Ids.Length; pos += c.Chunk)
        {
            var commit = Math.Min(c.Chunk, c.Ids.Length - pos);
            var end = Math.Min(c.Ids.Length, pos + commit + c.Lookahead);
            var n = stream.Step(new ReadOnlySpan<int>(c.Ids, pos, end - pos), commit, buffer);
            steps.Add(n);
            audio.AddRange(new ArraySegment<float>(buffer, 0, n));
        }
        return (audio.ToArray(), steps);
    }

    public static double Snr(float[] reference, float[] actual)
    {
        double signal = 0, noise = 0;
        for (var i = 0; i < reference.Length; i++)
        {
            signal += (double)reference[i] * reference[i];
            var d = (double)reference[i] - actual[i];
            noise += d * d;
        }
        return 10 * Math.Log10(signal / Math.Max(noise, 1e-30));
    }
}

public sealed class SpeechSynthesisTests
{
    readonly ITestOutputHelper output;

    public SpeechSynthesisTests(ITestOutputHelper output) => this.output = output;

    const double MinimumSnrDb = 50;

    [Fact]
    public void GoldenFixturesMatchTheLoadedModel()
    {
        SpeechAssets.Require();
        using var golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(SpeechAssets.Golden, "golden.json")));
        using var stream = File.OpenRead(SpeechAssets.ModelPath);
        var sha = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        Assert.Equal(golden.RootElement.GetProperty("model_sha256").GetString(), sha);
    }

    [Fact]
    public void StreamingAudioMatchesOnnxRuntime()
    {
        foreach (var c in SpeechAssets.Cases())
        {
            using var stream = new ChotuStream(SpeechAssets.Model, c.Voice, c.Chunk + c.Lookahead);
            var (audio, steps) = SpeechAssets.Run(stream, c);
            Assert.Equal(c.Steps, steps);
            Assert.Equal(c.Audio.Length, audio.Length);
            var snr = SpeechAssets.Snr(c.Audio, audio);
            Assert.True(snr >= MinimumSnrDb, $"case{c.Index} ({c.VoiceName}, chunk {c.Chunk}/{c.Lookahead}, path {SpeechKernels.Path}): SNR {snr:F1} dB against onnxruntime is below {MinimumSnrDb} dB");
        }
    }

    [Fact]
    public void GrowingTheWorkspaceMidStepKeepsTheAudio()
    {
        var c = SpeechAssets.Cases().OrderByDescending(x => x.Chunk).First();
        using var roomy = new ChotuStream(SpeechAssets.Model, c.Voice, c.Chunk + c.Lookahead, 4096);
        using var tight = new ChotuStream(SpeechAssets.Model, c.Voice, c.Chunk + c.Lookahead, 32);
        Assert.Equal(SpeechAssets.Run(roomy, c).Audio, SpeechAssets.Run(tight, c).Audio);
    }

    [Fact]
    public void ResetReplaysBitForBit()
    {
        var c = SpeechAssets.Cases().First();
        using var stream = new ChotuStream(SpeechAssets.Model, c.Voice, c.Chunk + c.Lookahead);
        var first = SpeechAssets.Run(stream, c).Audio;
        stream.Reset();
        var second = SpeechAssets.Run(stream, c).Audio;
        Assert.Equal(first, second);
    }

    [Fact]
    public void WarmStepsAllocateNothing()
    {
        var c = SpeechAssets.Cases().First();
        using var stream = new ChotuStream(SpeechAssets.Model, c.Voice, c.Chunk + c.Lookahead, 1024);
        var buffer = new float[ChotuStream.MaxSamples(c.Chunk)];
        void Pass()
        {
            stream.Reset();
            for (var pos = 0; pos < c.Ids.Length; pos += c.Chunk)
            {
                var commit = Math.Min(c.Chunk, c.Ids.Length - pos);
                var end = Math.Min(c.Ids.Length, pos + commit + c.Lookahead);
                stream.Step(new ReadOnlySpan<int>(c.Ids, pos, end - pos), commit, buffer);
            }
        }
        Pass();
        Pass();
        var before = GC.GetAllocatedBytesForCurrentThread();
        Pass();
        Assert.Equal(0, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    static bool ConstructorCountersEnabled()
    {
        if (Environment.GetEnvironmentVariable("NEEDLE_REQUIRE_CHOTU_ALLOC_COUNTERS") == "1")
            Assert.True(Mem.CountersEnabled, "The dedicated Chotu constructor regression must load a counter-enabled library.");
        return Mem.CountersEnabled;
    }

    [Fact]
    public void ChotuStreamConstructorRejectsInvalidVoicesBeforeNativeAllocation()
    {
        var counters = ConstructorCountersEnabled();
        var model = SpeechAssets.Model;
        var invalid = new[] { Array.Empty<float>(), new float[ChotuVoice.Dim - 1], new float[ChotuVoice.Dim + 1] };
        var beforeAllocs = Mem.Allocations;
        var beforeBytes = Mem.AllocatedBytes;
        foreach (var voice in invalid)
        {
            var error = Assert.Throws<ArgumentException>(() =>
            {
                using var rejected = new ChotuStream(model, voice, maxTokens: 16, initialFrames: 32);
            });
            Assert.Equal($"a voice has {ChotuVoice.Dim} values, got {voice.Length}", error.Message);
        }
        var precedence = Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            using var rejected = new ChotuStream(model, Array.Empty<float>(), maxTokens: 0, initialFrames: 32);
        });
        Assert.Equal("maxTokens", precedence.ParamName);
        if (counters)
        {
            var allocations = Mem.Allocations - beforeAllocs;
            var bytes = Mem.AllocatedBytes - beforeBytes;
            Assert.True(allocations == 0 && bytes == 0, $"Invalid voice constructors allocated {allocations} native blocks ({bytes} requested bytes).");
        }
    }

    [Fact]
    public void ChotuStreamConstructorValidVoiceStillProducesResettablePcm()
    {
        var counters = ConstructorCountersEnabled();
        var c = SpeechAssets.Cases().First();
        var model = SpeechAssets.Model;
        var beforeAllocs = Mem.Allocations;
        var beforeBytes = Mem.AllocatedBytes;
        using var stream = new ChotuStream(model, c.Voice, c.Chunk + c.Lookahead, 32);
        if (counters)
        {
            Assert.Equal(2L, Mem.Allocations - beforeAllocs);
            Assert.True(Mem.AllocatedBytes > beforeBytes);
        }

        var commit = Math.Min(c.Chunk, c.Ids.Length);
        var take = Math.Min(c.Ids.Length, commit + c.Lookahead);
        var input = new ReadOnlySpan<int>(c.Ids, 0, take);
        var buffer = new float[ChotuStream.MaxSamples(commit)];
        var n = stream.Step(input, commit, buffer);
        Assert.Equal(c.Steps[0], n);
        Assert.True(n > 0);
        var expected = buffer.AsSpan(0, n).ToArray();
        Assert.All(expected, sample => Assert.True(float.IsFinite(sample)));
        stream.Reset();
        Assert.Equal(0L, stream.PhonemePosition);
        Assert.Equal(0L, stream.FramePosition);
        Assert.Equal(n, stream.Step(input, commit, buffer));
        Assert.Equal(expected, buffer.AsSpan(0, n).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(8)]
    public void UndersizedStepCanRetryWithoutChangingHistory(int prefixSteps)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon);
        var voice = tts.Voice("af_heart", out var gb);
        const string sentence = "At nine, we set the box down and walk across the quiet room.";
        var ids = tts.PhonemeIds(tts.Phonemize(sentence + " " + sentence, gb));
        const int chunk = 8, lookahead = 8;
        using var control = new ChotuStream(tts.Model, voice, chunk + lookahead);
        using var retried = new ChotuStream(tts.Model, voice, chunk + lookahead);
        using var exactCapacity = new ChotuStream(tts.Model, voice, chunk + lookahead);
        float[] Render(ChotuStream stream, int pos, int capacity = 0)
        {
            var commit = Math.Min(chunk, ids.Length - pos);
            var buffer = new float[capacity == 0 ? ChotuStream.MaxSamples(commit) : capacity];
            var count = stream.Step(ids.AsSpan(pos, Math.Min(commit + lookahead, ids.Length - pos)), commit, buffer);
            Assert.InRange(count, 1, buffer.Length);
            Array.Resize(ref buffer, count);
            return buffer;
        }
        static void Same(float[] expected, float[] actual)
        {
            Assert.All(expected, sample => Assert.True(float.IsFinite(sample)));
            Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), actual.Select(BitConverter.SingleToInt32Bits));
        }
        var position = 0;
        for (var i = 0; i < prefixSteps; i++, position += chunk)
        {
            var prefix = Render(control, position);
            Same(prefix, Render(retried, position));
            Same(prefix, Render(exactCapacity, position));
        }
        var phonemePosition = retried.PhonemePosition;
        var framePosition = retried.FramePosition;
        var expected = Render(control, position);
        Assert.InRange(expected.Length, 2, ChotuStream.MaxSamples(chunk) - 1);
        var sentinel = BitConverter.Int32BitsToSingle(0x3e123456);
        foreach (var capacity in new[] { expected.Length - 1, 1 })
        {
            var rejected = Enumerable.Repeat(sentinel, capacity).ToArray();
            Assert.Throws<ArgumentException>(() => retried.Step(ids.AsSpan(position, Math.Min(chunk + lookahead, ids.Length - position)), chunk, rejected));
            Assert.Equal(phonemePosition, retried.PhonemePosition);
            Assert.Equal(framePosition, retried.FramePosition);
            Assert.All(rejected, sample => Assert.Equal(BitConverter.SingleToInt32Bits(sentinel), BitConverter.SingleToInt32Bits(sample)));
        }
        Same(expected, Render(retried, position));
        Same(expected, Render(exactCapacity, position, expected.Length));
        Assert.Equal(control.PhonemePosition, retried.PhonemePosition);
        Assert.Equal(control.FramePosition, retried.FramePosition);
        Assert.Equal(control.PhonemePosition, exactCapacity.PhonemePosition);
        Assert.Equal(control.FramePosition, exactCapacity.FramePosition);
        var continuation = Render(control, position + chunk);
        Same(continuation, Render(retried, position + chunk));
        Same(continuation, Render(exactCapacity, position + chunk));
    }

    [Fact]
    public void WarmExactCapacityStepsAllocateNothing()
    {
        var c = SpeechAssets.Cases().First();
        const int chunk = 8, lookahead = 8;
        using var stream = new ChotuStream(SpeechAssets.Model, c.Voice, chunk + lookahead, 1024);
        var window = c.Ids.AsSpan(0, chunk + lookahead);
        var roomy = new float[ChotuStream.MaxSamples(chunk)];
        int count = stream.Step(window, chunk, roomy);
        Assert.InRange(count, 1, roomy.Length - 1);
        var tight = new float[count];
        for (var i = 0; i < 2; i++)
        {
            stream.Reset();
            Assert.Equal(count, stream.Step(window, chunk, tight));
        }
        var before = GC.GetAllocatedBytesForCurrentThread();
        stream.Reset();
        int actual = stream.Step(window, chunk, tight);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(count, actual);
        Assert.Equal(0, allocated);
        Assert.Equal(roomy.Take(count).Select(BitConverter.SingleToInt32Bits), tight.Select(BitConverter.SingleToInt32Bits));
    }

    static void SaveVoice(string path, float[] samples)
    {
        var bytes = new byte[samples.Length * sizeof(float)];
        Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);
    }

    static void AssertVoiceBits(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
    }

    static (float[] Voice, long Bytes) MeasureVoice(Func<float[]> read)
    {
        long start = GC.GetAllocatedBytesForCurrentThread();
        var voice = read();
        return (voice, GC.GetAllocatedBytesForCurrentThread() - start);
    }

    [Fact]
    public void VoiceLoadReturnsOneOwnedFeatureArray()
    {
        string path = Path.GetTempFileName();
        try
        {
            float[] pattern = [0f, -0f, 1f, -1f, float.Epsilon, -float.Epsilon, 0.25f, -2f];
            var expected = new float[ChotuVoice.Dim];
            for (int i = 0; i < expected.Length; i++) expected[i] = pattern[i % pattern.Length];
            SaveVoice(path, expected);
            Func<float[]> read = () => ChotuVoice.Load(path);
            AssertVoiceBits(expected, read());
            _ = MeasureVoice(read);
            _ = MeasureVoice(read);
            var first = MeasureVoice(read);
            var second = MeasureVoice(read);
            AssertVoiceBits(expected, first.Voice);
            AssertVoiceBits(expected, second.Voice);
            Assert.NotSame(first.Voice, second.Voice);
            first.Voice[0] = 1f;
            AssertVoiceBits(expected, second.Voice);
            using (var reopened = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                Assert.Equal((long)ChotuVoice.Dim * sizeof(float), reopened.Length);
            output.WriteLine($"Voice load managed bytes: {first.Bytes},{second.Bytes}; actual framework {typeof(ChotuVoice).Assembly.GetCustomAttributes(typeof(System.Runtime.Versioning.TargetFrameworkAttribute), false).Cast<System.Runtime.Versioning.TargetFrameworkAttribute>().Single().FrameworkName}");
            long payload = ChotuVoice.Dim * sizeof(float);
            Assert.InRange(first.Bytes, payload, 2 * payload - 1);
            Assert.InRange(second.Bytes, payload, 2 * payload - 1);
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData(223)]
    [InlineData(225)]
    [InlineData(4096)]
    public void VoiceLoadReportsOrdinaryWrongFeatureCount(int count)
    {
        string directory = Path.Combine(Path.GetTempPath(), "needle-voice-" + Guid.NewGuid().ToString("N"));
        const string name = "btest";
        Assert.False(File.Exists(name));
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, name + ".bin");
        try
        {
            SaveVoice(path, new float[count]);
            var ex = Assert.Throws<InvalidDataException>(() => ChotuVoice.Load(path));
            Assert.Equal($"{path} has {count * sizeof(float)} bytes; a Chotu voice is {ChotuVoice.Dim} float32 values ({ChotuVoice.Dim * sizeof(float)} bytes)", ex.Message);
            var parseError = Assert.Throws<InvalidDataException>(() => ChotuVoice.Parse(name, directory, out _));
            Assert.Equal(ex.Message, parseError.Message);
            using (var reopened = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                Assert.Equal((long)count * sizeof(float), reopened.Length);
            var expected = new float[ChotuVoice.Dim];
            SaveVoice(path, expected);
            AssertVoiceBits(expected, ChotuVoice.Load(path));
            AssertVoiceBits(expected, ChotuVoice.Parse(name, directory, out var british));
            Assert.True(british);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void VoiceBlendIsTheWeightedMean()
    {
        var c = SpeechAssets.Cases().First(x => x.Blend != null);
        var voice = ChotuVoice.Parse($"{c.VoiceName}:0.5,{c.Blend}:0.5", Path.Combine(SpeechAssets.Chotu, "voices"), out _);
        for (var i = 0; i < voice.Length; i++) Assert.Equal(c.Voice[i], voice[i], 6);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public void FinitePositiveVoiceWeightsPreserveTheNormalizedBlend(bool britishMajority, bool totalOverflows)
    {
        var large = totalOverflows ? 2.5e38f : 2e38f;
        var small = totalOverflows ? 1.25e38f : 1e38f;
        Assert.True(float.IsFinite(large) && float.IsFinite(small));
        Assert.Equal(large, 2f * small);
        Assert.Equal(totalOverflows, float.IsPositiveInfinity(large + small));
        Assert.True(float.IsPositiveInfinity(large * 2f));

        var suffix = Guid.NewGuid().ToString("N");
        var directory = Path.Combine(Path.GetTempPath(), "needle-chotu-voice-" + suffix);
        var britishName = "bblend" + suffix;
        var americanName = "ablend" + suffix;
        Directory.CreateDirectory(directory);
        try
        {
            var british = new float[ChotuVoice.Dim];
            var american = new float[ChotuVoice.Dim];
            var britValues = new[] { 0.25f, -0.5f, 1f, 2f };
            var amerValues = new[] { 0.125f, 0.25f, -0.5f, 1f };
            for (var i = 0; i < british.Length; i++)
            {
                british[i] = britValues[i % britValues.Length];
                american[i] = amerValues[i % amerValues.Length];
            }

            void Save(string name, float[] samples)
            {
                var bytes = new byte[samples.Length * sizeof(float)];
                Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
                File.WriteAllBytes(Path.Combine(directory, name + ".bin"), bytes);
            }

            Save(britishName, british);
            Save(americanName, american);
            Assert.Equal(british, ChotuVoice.Load(Path.Combine(directory, britishName + ".bin")));
            Assert.Equal(american, ChotuVoice.Load(Path.Combine(directory, americanName + ".bin")));

            var normal = britishMajority ? $"{britishName}:2,{americanName}:1" : $"{britishName}:1,{americanName}:2";
            var largeSpec = totalOverflows ? "2.5e38" : "2e38";
            var smallSpec = totalOverflows ? "1.25e38" : "1e38";
            var extreme = britishMajority ? $"{britishName}:{largeSpec},{americanName}:{smallSpec}" : $"{britishName}:{smallSpec},{americanName}:{largeSpec}";
            var expected = ChotuVoice.Parse(normal, directory, out var expectedBritish);
            Assert.Equal(britishMajority, expectedBritish);
            for (var i = 0; i < expected.Length; i++)
            {
                var mean = britishMajority ? (2f * british[i] + american[i]) / 3f : (british[i] + 2f * american[i]) / 3f;
                Assert.Equal(mean, expected[i]);
            }

            var actual = ChotuVoice.Parse(extreme, directory, out var actualBritish);
            var equal = actual.Length == expected.Length;
            for (var i = 0; equal && i < expected.Length; i++)
                equal = float.IsFinite(actual[i]) && Math.Abs(actual[i] - expected[i]) <= 1e-6f;
            Assert.True(equal && expectedBritish == actualBritish,
                $"Finite scaled weights changed the blend: lane0 {expected[0]} -> {actual[0]}, lane3 {expected[3]} -> {actual[3]}, British {expectedBritish} -> {actualBritish}.");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void BritishVoicesSelectBritishEnglish()
    {
        ChotuVoice.Parse("bf_emma", Path.Combine(SpeechAssets.Chotu, "voices"), out var gb);
        Assert.True(gb);
        ChotuVoice.Parse("af_heart:0.8,bm_lewis:0.2", Path.Combine(SpeechAssets.Chotu, "voices"), out gb);
        Assert.False(gb);
    }

    [Fact]
    public void TextToSpeechProducesTheSameAudioAsTheStream()
    {
        var c = SpeechAssets.Cases().First();
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon) { ChunkSize = c.Chunk, Lookahead = c.Lookahead };
        using var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(SpeechAssets.Golden, "case0", "meta.json")));
        Assert.Equal(c.Ids, tts.PhonemeIds(meta.RootElement.GetProperty("ipa").GetString()!));
        var audio = tts.SpeakPhonemes(meta.RootElement.GetProperty("ipa").GetString()!, c.Voice);
        Assert.True(SpeechAssets.Snr(c.Audio, audio) >= MinimumSnrDb);
    }

    [Theory]
    [InlineData("Streaming speech arrives while the text is still being written, one fragment at a time.")]
    [InlineData("Hello world! How are you doing today? I'm fine, thank you.")]
    [InlineData("Dr. Smith said the door opens at 10:30, so bring the key; it is late.")]
    public void DuplexStreamMatchesTheOneShotPath(string text)
    {
        using var tts = new TextToSpeech(SpeechAssets.Chotu, SpeechAssets.Lexicon);
        var oneShot = tts.Speak(text, "af_heart");
        var voice = tts.Voice("af_heart", out var gb);
        var streamed = new List<float>();
        using (var duplex = tts.Stream(voice, gb))
        {
            void Sink(ReadOnlySpan<float> s) => streamed.AddRange(s.ToArray());
            var words = text.Split(' ');
            for (var i = 0; i < words.Length; i++) duplex.Push(i == 0 ? words[i] : " " + words[i], Sink);
            duplex.Finish(Sink);
        }
        Assert.True(streamed.Count > 24000, $"expected more than a second of audio, got {streamed.Count} samples");
        Assert.Equal(oneShot.Length, streamed.Count);
        Assert.Equal(oneShot, streamed.ToArray());
    }
}

public sealed class SpeechKernelTests
{
    [Fact]
    public unsafe void RealFftMatchesTheDefinition()
    {
        var fft = new RealFft(512);
        var rng = new Random(7);
        var x = Enumerable.Range(0, 512).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var re = new float[257];
        var im = new float[257];
        var back = new float[512];
        fixed (float* px = x, pr = re, pi = im, pb = back)
        {
            fft.Forward(px, pr, pi);
            for (var k = 0; k <= 256; k++)
            {
                double sr = 0, si = 0;
                for (var n = 0; n < 512; n++)
                {
                    var a = -2 * Math.PI * k * n / 512;
                    sr += x[n] * Math.Cos(a);
                    si += x[n] * Math.Sin(a);
                }
                Assert.True(Math.Abs(sr - re[k]) < 2e-4 && Math.Abs(si - im[k]) < 2e-4, $"bin {k}: ({re[k]}, {im[k]}) vs ({sr}, {si})");
            }
            fft.Inverse(pr, pi, pb);
        }
        for (var n = 0; n < 512; n++) Assert.True(Math.Abs(x[n] - back[n]) < 1e-5, $"sample {n}: {back[n]} vs {x[n]}");
    }

    [Fact]
    public unsafe void PackedGemmMatchesNaiveProduct()
    {
        var rng = new Random(3);
        foreach (var (m, k, n) in new[] { (1, 5, 3), (6, 96, 288), (7, 160, 480), (13, 33, 49), (61, 320, 160), (2, 48, 772) })
        {
            var x = Enumerable.Range(0, m * k).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
            var w = Enumerable.Range(0, k * n).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
            var bias = Enumerable.Range(0, (n + 15) / 16 * 16).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray();
            var packed = new float[SpeechKernels.PackedLength(k, n)];
            var y = Enumerable.Range(0, m * n).Select(i => (float)i * 1e-3f).ToArray();
            var start = (float[])y.Clone();
            fixed (float* px = x, pp = packed, pb = bias, py = y)
            {
                SpeechKernels.Pack(w, k, n, pp);
                SpeechKernels.Gemm(px, k, m, k, pp, pb, py, n, n, true);
            }
            for (var r = 0; r < m; r++)
            for (var c = 0; c < n; c++)
            {
                double s = start[r * n + c] + bias[c];
                for (var i = 0; i < k; i++) s += (double)x[r * k + i] * w[i * n + c];
                Assert.True(Math.Abs(s - y[r * n + c]) < 1e-3, $"{m}x{k}x{n} at ({r},{c}): {y[r * n + c]} vs {s}");
            }
        }
    }

    [Fact]
    public void ExpAndSinCosAreAccurate()
    {
        for (var x = -80.0f; x < 80f; x += 0.37f)
        {
            var e = VectorMath.Exp(x);
            Assert.True(Math.Abs(e - Math.Exp(x)) <= 4e-7 * Math.Exp(x), $"exp({x})");
        }
        for (var x = -3000.0f; x < 3000f; x += 1.1f)
        {
            VectorMath.SinCos(x, out var s, out var c);
            Assert.True(Math.Abs(s - Math.Sin(x)) < 2e-6 && Math.Abs(c - Math.Cos(x)) < 2e-6, $"sincos({x})");
        }
        for (var x = -5f; x < 5f; x += 0.01f)
        {
            var erf = VectorMath.Erf(x);
            Assert.True(Math.Abs(erf - Erf(x)) < 2e-6, $"erf({x})");
        }
    }

    static double Erf(double x)
    {
        var t = 1 / (1 + 0.5 * Math.Abs(x));
        var y = 1 - t * Math.Exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? y : -y;
    }
}

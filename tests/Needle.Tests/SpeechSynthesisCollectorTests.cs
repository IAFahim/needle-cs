using System;
using System.Collections.Generic;
using System.Threading;
using System.Reflection;
using Xunit;

namespace Needle.Tests;

[CollectionDefinition("OwnedSpeechCollectorAllocations", DisableParallelization = true)]
public sealed class OwnedSpeechCollectorAllocationCollection { }

[Collection("OwnedSpeechCollectorAllocations")]
public sealed class SpeechSynthesisCollectorTests
{
    sealed class Backend : ISpeechBackend
    {
        readonly int[] blocks;
        readonly float[] pcm;
        public Backend(int[] blocks)
        {
            this.blocks = blocks;
            pcm = new float[32768];
        }

        public string EngineId => "external";
        public string Locale => "en-US";
        public string VoiceId => "example";
        public int SampleRate => 24000;
        public void Dispose() { }

        public int Synthesize(string text, AudioSink sink, CancellationToken cancellation)
        {
            int total = 0;
            foreach (int n in blocks)
            {
                for (int i = 0; i < n; i++) pcm[i] = Value(total + i);
                sink(pcm.AsSpan(0, n));
                total += n;
            }
            pcm.AsSpan().Clear();
            return total;
        }
    }

    sealed class EscapingBackend : ISpeechBackend
    {
        public AudioSink? Escaped;
        public bool Fail;
        public string EngineId => "external";
        public string Locale => "en-US";
        public string VoiceId => "example";
        public int SampleRate => 24000;
        public void Dispose() { }
        public int Synthesize(string text, AudioSink sink, CancellationToken cancellation)
        {
            Escaped = sink;
            sink(new float[1024]);
            if (Fail) throw new InvalidOperationException("provider failed");
            return 1024;
        }
    }

    static void AssertCaptureCleared(AudioSink escaped, AudioSink? user = null)
    {
        const BindingFlags fields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        foreach (var field in escaped.Target!.GetType().GetFields(fields))
        {
            var value = field.GetValue(escaped.Target);
            Assert.False(value is float[]);
            if (user != null) Assert.NotSame(user, value);
            if (!field.FieldType.IsValueType || value == null) continue;
            foreach (var nested in field.FieldType.GetFields(fields))
            {
                var nestedValue = nested.GetValue(value);
                Assert.False(nestedValue is float[]);
                if (user != null) Assert.NotSame(user, nestedValue);
            }
        }
        Assert.Throws<InvalidOperationException>(() => escaped(new float[1]));
    }

    [Fact]
    public void EscapedCallbacksDoNotRetainOwnedPcmOrUserSink()
    {
        using var backend = new EscapingBackend();
        var pcm = SpeechSynthesis.Speak(backend, "external", "en-US", "example", 24000, "neutral");
        Assert.Equal(1024, pcm.Length);
        AssertCaptureCleared(backend.Escaped!);
        backend.Fail = true;
        Assert.Throws<InvalidOperationException>(() =>
            SpeechSynthesis.Speak(backend, "external", "en-US", "example", 24000, "neutral"));
        AssertCaptureCleared(backend.Escaped!);

        var calls = 0;
        AudioSink user = _ => calls++;
        backend.Fail = false;
        Assert.Equal(1024, SpeechSynthesis.Stream(backend, "external", "en-US", "example", 24000, "neutral", user));
        Assert.Equal(1, calls);
        AssertCaptureCleared(backend.Escaped!, user);
        backend.Fail = true;
        Assert.Throws<InvalidOperationException>(() =>
            SpeechSynthesis.Stream(backend, "external", "en-US", "example", 24000, "neutral", user));
        Assert.Equal(2, calls);
        AssertCaptureCleared(backend.Escaped!, user);
    }

    static float Value(int i) => (i % 13 == 0) ? -0f : (i % 251 - 125) / 128f;
    static readonly AudioSink Discard = static _ => { };

    static float[] Speak(Backend b) =>
        SpeechSynthesis.Speak(b, "external", "en-US", "example", 24000, "neutral", validateFinitePcm: true);
    static int Stream(Backend b) =>
        SpeechSynthesis.Stream(b, "external", "en-US", "example", 24000, "neutral", Discard, validateFinitePcm: true);

    static float[] ArrayAllocations(int[] blocks)
    {
        float[] pcm = Array.Empty<float>();
        int written = 0;
        foreach (int n in blocks)
        {
            int end = checked(written + n);
            if (end > pcm.Length)
            {
                int growth = pcm.Length <= int.MaxValue / 2 ? Math.Max(1024, pcm.Length * 2) : end;
                Array.Resize(ref pcm, Math.Max(end, growth));
            }
            written = end;
        }
        if (pcm.Length != written) Array.Resize(ref pcm, written);
        return pcm;
    }

    public static IEnumerable<object[]> Shapes()
    {
        yield return new object[] { new[] { 1 } };
        yield return new object[] { new[] { 1023 } };
        yield return new object[] { new[] { 1024 } };
        yield return new object[] { new[] { 1025 } };
        yield return new object[] { new[] { 512, 512 } };
        yield return new object[] { new[] { 20, 20 } };
        yield return new object[] { new[] { 10000, 10000 } };
        yield return new object[] { new[] { 16384, 16384 } };
        yield return new object[] { new[] { 32768 } };
        yield return new object[] { new[] { 32768, 1, 330, 32768, 3 } };
        var many = new int[64];
        Array.Fill(many, 257);
        yield return new object[] { many };
        var tiny = new int[65];
        Array.Fill(tiny, 1);
        yield return new object[] { tiny };
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void OwnedOutputUsesOnlyCommonStreamAndExactCollectorArrayAllocations(int[] blocks)
    {
        using var backend = new Backend(blocks);
        var expected = Speak(backend);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(Value(i)), BitConverter.SingleToInt32Bits(expected[i]));
        var second = Speak(backend);
        Assert.NotSame(expected, second);
        Assert.Equal(expected, second);
        for (int i = 0; i < 8; i++)
        {
            GC.KeepAlive(Speak(backend));
            GC.KeepAlive(ArrayAllocations(blocks));
            Stream(backend);
        }

        const int repeats = 16;
        long common, arrays, actual;
        int streamCount = 0;
        Assert.True(GC.TryStartNoGCRegion(128L * 1024 * 1024, 64L * 1024 * 1024), "Could not reserve a no-GC region for owned PCM allocation checks.");
        try
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < repeats; i++) streamCount += Stream(backend);
            common = GC.GetAllocatedBytesForCurrentThread() - before;
            before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < repeats; i++) GC.KeepAlive(ArrayAllocations(blocks));
            arrays = GC.GetAllocatedBytesForCurrentThread() - before;
            before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < repeats; i++) GC.KeepAlive(Speak(backend));
            actual = GC.GetAllocatedBytesForCurrentThread() - before;
        }
        finally { GC.EndNoGCRegion(); }
        Console.WriteLine($"allocated samples={expected.Length} repeats={repeats} owned={actual} common={common} arrays={arrays}");
        Assert.Equal(expected.Length * repeats, streamCount);
        Assert.True(actual == common + arrays, $"owned {actual}, common {common}, PCM arrays {arrays}");
    }
}

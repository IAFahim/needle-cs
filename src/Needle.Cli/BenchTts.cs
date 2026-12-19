using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using Needle;

namespace Needle.Cli;

internal static class BenchTts
{
    public const string DefaultText = "The voice you are hearing right now fits inside zero point nine seven megabytes. It runs on a single CPU core, faster than real time, and it streams audio while the text is still arriving. Every game character, every assistant and every tool can speak without a network connection.";

    public const string Usage = "needle bench-tts <chotu-dir> [--lexicon <misaki-dir>] [--voice af_heart] [--text TEXT] [--ipa] [--chunk 8] [--lookahead 8] [--reps 20] [--json]";

    public static int Run(string modelDirectory, string[] options)
    {
        string? lexicon = null;
        var voiceSpec = "af_heart";
        var text = DefaultText;
        int chunk = 8, lookahead = 8, reps = 20;
        var json = false;
        var ipa = false;
        for (var i = 0; i < options.Length; i++)
        {
            string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
            switch (options[i])
            {
                case "--lexicon": lexicon = Next(); break;
                case "--voice": voiceSpec = Next(); break;
                case "--text": text = Next(); break;
                case "--chunk": chunk = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--lookahead": lookahead = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--reps": reps = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--json": json = true; break;
                case "--ipa": ipa = true; break;
                default: throw new ArgumentException($"unknown option {options[i]}");
            }
        }
        if (chunk < 1 || lookahead < 0 || reps < 1) throw new ArgumentException("--chunk and --reps must be at least 1 and --lookahead at least 0");
        var load = Stopwatch.StartNew();
        using var tts = new TextToSpeech(modelDirectory, lexicon);
        var loadMs = load.Elapsed.TotalMilliseconds;
        var voice = tts.Voice(voiceSpec, out var gb);
        var g2p = Stopwatch.StartNew();
        var phonemes = ipa ? text : tts.Phonemize(text, gb);
        var g2pMs = g2p.Elapsed.TotalMilliseconds;
        var ids = tts.PhonemeIds(phonemes);
        using var stream = new ChotuStream(tts.Model, voice, chunk + lookahead);
        var buffer = new float[ChotuStream.MaxSamples(chunk)];
        double best = double.MaxValue, bestFirst = double.MaxValue;
        long samples = 0;
        var steps = new List<double>();
        long managed = 0;
        for (var r = 0; r < reps; r++)
        {
            stream.Reset();
            samples = 0;
            var stepTimes = new double[(ids.Length + chunk - 1) / chunk];
            var before = GC.GetAllocatedBytesForCurrentThread();
            var t0 = Stopwatch.GetTimestamp();
            var first = -1.0;
            var s = 0;
            for (var pos = 0; pos < ids.Length; pos += chunk)
            {
                var commit = Math.Min(chunk, ids.Length - pos);
                var end = Math.Min(ids.Length, pos + commit + lookahead);
                var ts = Stopwatch.GetTimestamp();
                samples += stream.Step(new ReadOnlySpan<int>(ids, pos, end - pos), commit, buffer);
                var now = Stopwatch.GetTimestamp();
                stepTimes[s++] = (now - ts) * 1000.0 / Stopwatch.Frequency;
                if (first < 0) first = (now - t0) * 1000.0 / Stopwatch.Frequency;
            }
            var elapsed = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            managed = GC.GetAllocatedBytesForCurrentThread() - before;
            if (elapsed < best)
            {
                best = elapsed;
                steps = stepTimes.ToList();
            }
            bestFirst = Math.Min(bestFirst, first);
        }
        steps.Sort();
        var seconds = samples / (double)ChotuModel.SampleRate;
        var rtf = best / 1000 / seconds;
        var p50 = steps[steps.Count / 2];
        var p99 = steps[Math.Min(steps.Count - 1, (int)Math.Ceiling(steps.Count * 0.99) - 1)];
        if (json)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{{\"audio_s\":{seconds:F3},\"best_ms\":{best:F3},\"rtf\":{rtf:F6},\"x_realtime\":{1 / rtf:F1},\"first_chunk_ms\":{bestFirst:F3},\"step_p50_ms\":{p50:F3},\"step_p99_ms\":{p99:F3},\"phonemes\":{ids.Length},\"g2p_ms\":{g2pMs:F2},\"load_ms\":{loadMs:F1},\"weights_mb\":{tts.Model.WeightBytes / 1e6:F2},\"managed_bytes_last_rep\":{managed},\"path\":\"{SpeechKernels.Path}\",\"tier\":\"{Tiers.Active}\"}}"));
        }
        else
        {
            Console.WriteLine($"path {SpeechKernels.Path} (tier {Tiers.Active}), load {loadMs:F1} ms, weights {tts.Model.WeightBytes / 1e6:F2} MB, g2p {g2pMs:F2} ms for {ids.Length} phonemes");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"audio {seconds:F2} s in {best:F2} ms: RTF {rtf:F5} ({1 / rtf:F0}x real time), first chunk {bestFirst:F3} ms, step p50 {p50:F3} ms p99 {p99:F3} ms, managed bytes last rep {managed}"));
        }
        return 0;
    }
}

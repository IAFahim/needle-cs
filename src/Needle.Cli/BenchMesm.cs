using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using Needle;

namespace Needle.Cli;

internal static class BenchMesm
{
    public const string DefaultText = BenchTts.DefaultText;

    public const string Usage = "needle bench-mesm <model.pdn5> [--lexicon <us_neon.plx3|misaki-dir>] [--text TEXT] [--ipa] [--ids 0,1,2,0] [--speed 1.0] [--reps 20] [--json]";

    public static int Run(string modelPath, string[] options)
    {
        string? lexicon = null;
        string text = DefaultText;
        string? rawIds = null;
        bool ipa = false;
        bool json = false;
        float speed = 1f;
        int reps = 20;
        for (int i = 0; i < options.Length; i++)
        {
            string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
            switch (options[i])
            {
                case "--lexicon": lexicon = Next(); break;
                case "--text": text = Next(); break;
                case "--ids": rawIds = Next(); break;
                case "--ipa": ipa = true; break;
                case "--speed": speed = float.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--reps": reps = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--json": json = true; break;
                default: throw new ArgumentException($"unknown option {options[i]}");
            }
        }
        if (reps < 1) throw new ArgumentException("--reps must be at least 1");
        if (!(speed > 0f)) throw new ArgumentException("--speed must be positive");

        var load = Stopwatch.StartNew();
        using var model = MesmModel.Load(modelPath);
        double loadMs = load.Elapsed.TotalMilliseconds;

        int[] ids;
        double g2pMs = 0;
        if (rawIds != null)
        {
            ids = rawIds.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        }
        else if (ipa)
        {
            ids = MesmTokenizer.Encode(text);
        }
        else
        {
            var g2p = Stopwatch.StartNew();
            string phonemes = Phonemize(text, lexicon, modelPath);
            g2pMs = g2p.Elapsed.TotalMilliseconds;
            ids = MesmTokenizer.Encode(phonemes);
        }

        using var stream = new MesmStream(model);
        double best = double.MaxValue;
        double bestFirst = double.MaxValue;
        var repMs = new List<double>(reps);
        var bestSteps = new List<double>();
        long samples = 0;
        long managed = 0;
        var stepTimes = new List<double>(64);
        double first = -1;
        long t0 = 0;
        long prev = 0;
        AudioSink sink = _ =>
        {
            long now = Stopwatch.GetTimestamp();
            double dt = (now - prev) * 1000.0 / Stopwatch.Frequency;
            stepTimes.Add(dt);
            if (first < 0) first = (now - t0) * 1000.0 / Stopwatch.Frequency;
            prev = now;
        };

        for (int r = 0; r < reps; r++)
        {
            samples = 0;
            stepTimes.Clear();
            first = -1;
            t0 = Stopwatch.GetTimestamp();
            prev = t0;
            long before = GC.GetAllocatedBytesForCurrentThread();
            samples = stream.Stream(ids, sink, speed, 1);
            managed = GC.GetAllocatedBytesForCurrentThread() - before;
            double elapsed = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            repMs.Add(elapsed);
            if (elapsed < best)
            {
                best = elapsed;
                bestSteps.Clear();
                bestSteps.AddRange(stepTimes);
            }
            if (first >= 0 && first < bestFirst) bestFirst = first;
        }

        repMs.Sort();
        bestSteps.Sort();
        double median = repMs[repMs.Count / 2];
        double seconds = samples / (double)MesmModel.SampleRate;
        double rtf = best / 1000.0 / Math.Max(seconds, 1e-6);
        double p50 = bestSteps.Count > 0 ? bestSteps[bestSteps.Count / 2] : 0;
        double p99 = bestSteps.Count > 0 ? bestSteps[Math.Min(bestSteps.Count - 1, (int)Math.Ceiling(bestSteps.Count * 0.99) - 1)] : 0;

        if (json)
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{{\"audio_s\":{seconds:F3},\"best_ms\":{best:F3},\"median_ms\":{median:F3},\"rtf\":{rtf:F6},\"x_realtime\":{1 / rtf:F1},\"first_chunk_ms\":{bestFirst:F3},\"step_p50_ms\":{p50:F3},\"step_p99_ms\":{p99:F3},\"tokens\":{ids.Length},\"samples\":{samples},\"g2p_ms\":{g2pMs:F2},\"load_ms\":{loadMs:F1},\"weights_mb\":{model.WeightBytes / 1e6:F2},\"managed_bytes_last_rep\":{managed},\"path\":\"{MesmKernels.Path}\",\"tier\":\"{Tiers.Active}\"}}"));
        }
        else
        {
            Console.WriteLine($"path {MesmKernels.Path} (tier {Tiers.Active}), load {loadMs:F1} ms, weights {model.WeightBytes / 1e6:F2} MB, g2p {g2pMs:F2} ms for {ids.Length} tokens");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"audio {seconds:F2} s in {best:F2} ms (median {median:F2} ms): RTF {rtf:F5} ({1 / rtf:F0}x real time), first chunk {bestFirst:F3} ms, step p50 {p50:F3} ms p99 {p99:F3} ms, managed bytes last rep {managed}"));
        }
        return 0;
    }

    internal static string Phonemize(string text, string? lexiconPath, string modelPath)
    {
        if (lexiconPath != null)
        {
            if (Directory.Exists(lexiconPath))
                return new EnglishG2P(Path.Combine(lexiconPath, "us_gold.json"), Path.Combine(lexiconPath, "us_silver.json")).Phonemize(text);
            return Plx3Lexicon.Load(lexiconPath).Phonemize(text);
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        string? parent = dir != null ? Path.GetDirectoryName(dir) : null;
        if (parent != null)
        {
            string plx = Path.Combine(parent, "frontend", "us_neon.plx3");
            if (File.Exists(plx)) return Plx3Lexicon.Load(plx).Phonemize(text);
        }
        string localPlx = Path.Combine(dir ?? ".", "us_neon.plx3");
        if (File.Exists(localPlx)) return Plx3Lexicon.Load(localPlx).Phonemize(text);
        throw new FileNotFoundException("Missing lexicon; pass --lexicon <us_neon.plx3|misaki-dir>.");
    }
}

using System;
using System.Collections.Generic;
using System.Linq;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using Needle;
using Needle.Cli;

try
{
    return args switch
    {
        ["cpu"] => CpuInfo.Run(),
        ["verify", var model, var golden] => Verify(model, golden),
        ["bench", var model, .. var options] => BenchKernels.Run(model, options),
        ["bench-e2e", var model, var tools, .. var options] => BenchE2E.Run(model, tools, options),
        ["decode-hash", var hmodel, var htools, .. var hoptions] => DecodeHash.Run(hmodel, htools, hoptions),
        ["bench-contention", var cmodel, var ctools, .. var coptions] => BenchContention.Run(cmodel, ctools, coptions),
        ["generate", var model, var text, .. var count] => Generate(model, text, count.Length > 0 ? int.Parse(count[0]) : 80),
        ["transcribe", var model, var wav, .. var options] => Transcribe(model, wav, options),
        ["peel-check", "--help" or "-h"] => PeelCheck.Help(Console.Out),
        ["peel-check", var directory] => PeelCheck.Run(directory, Console.Out),
#if NEEDLE_EXPERIMENTAL_PEEL_RECOGNITION
        ["peel-recognize", "--help" or "-h"] => PeelRecognize.Help(Console.Out),
        ["peel-recognize", .. var peelOptions] => PeelRecognize.Run(peelOptions, Console.Out, Console.Error),
#endif
        ["stream", var model, var wav, .. var soptions] => StreamClip(model, wav, soptions),
        ["voice", var needle, var whistle, var tools, var wav, .. var voptions] => Voice(needle, whistle, tools, wav, voptions),
        ["embed", var model, var text] => EmbedText(model, text),
        ["say", var tdir, var ttext, var twav, .. var toptions] => Say(tdir, ttext, twav, toptions),
        ["say-mesm", var mmodel, var mtext, var mwav, .. var moptions] => SayMesm(mmodel, mtext, mwav, moptions),
        ["bench-tts", var bdir, .. var boptions] => BenchTts.Run(bdir, boptions),
        ["bench-mesm", var bmmodel, .. var bmoptions] => BenchMesm.Run(bmmodel, bmoptions),
        ["speechd", .. var sdoptions] => SpeechdMesm.Run(sdoptions),
        ["eval", var smodel2, .. var suiteOptions] when suiteOptions.Contains("--suite") => EvalSuites.Run(smodel2, suiteOptions),
        ["eval", var model, var dataset, .. var options] => Eval.Run(model, dataset, options),
        ["call", var model, var tools, .. var queries] => Call(model, tools, queries),
        ["run", var rmodel, var rtools, var query, .. var rrest] => Run(rmodel, rtools, query, rrest),
        ["serve", var smodel, var stools, .. var srest] => Serve.Run(smodel, stools, srest),
        ["prime", var pmodel, var ptools, var pout, .. var prest] => Prime.Run(pmodel, ptools, pout, prest),
        _ => Usage(),
    };
}
catch (Exception e) when (e is FormatException or OverflowException or ArgumentException)
{
    Console.Error.WriteLine(e.Message);
    return Usage();
}
catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException or InvalidOperationException or IndexOutOfRangeException)
{
    Console.Error.WriteLine($"needle: {e.GetType().Name}: {e.Message}");
    return 1;
}

static int Usage()
{
    Console.Error.WriteLine("needle cpu");
    Console.Error.WriteLine("needle verify <model.cact> <golden-dir>");
    Console.Error.WriteLine("needle run <model.cact> <tools.json> <query> [repeat]");
    Console.Error.WriteLine("needle bench <needle3.cact> [--threads 4] [--json]");
    Console.Error.WriteLine("needle bench-e2e <needle3.cact> <tools.json> [--threads 1,2,4] [--reps N] [--sets golden|game|all] [--api span|text] [--profile] [--json] [--system TEXT] [--auto-date] [--reasoning N] [--retrieval K] [--product] [--max-managed-bytes N] [--max-native-allocs N]");
    Console.Error.WriteLine("needle bench-contention <needle3.cact> <tools.json> [--threads 4] [--hogs 0,N] [--policies default,game] [--gap-us 0,300] [--asks 6] [--decode 40] [--paths session-default,host-game,agent-post-game,...] [--no-engine]");
    Console.Error.WriteLine("needle decode-hash <needle3.cact> <tools.json> [--threads 1,2,3,4,6,8] [--decode 48]");
    Console.Error.WriteLine(Eval.Usage);
    Console.Error.WriteLine(EvalSuites.Usage);
    Console.Error.WriteLine("needle serve <needle3.cact> <tools.json> [options] (stdin JSON lines -> stdout replies)");
    Console.Error.WriteLine("needle prime <model.cact> <tools.json> <out.prefix> [--system TEXT] [--context N] [--threads N] [--max-reasoning N] [--max-calls N]");
    Console.Error.WriteLine("needle call <model.cact> <tools.json> [query ...] [--no-date] [--retrieval K] [--prefix <out.prefix>]");
    Console.Error.WriteLine("needle transcribe <whistle.cact> <clip.wav> [--language xx] [--words] [--keywords a,b] [--repeat n] [--threads n]");
    Console.Error.WriteLine("needle stream <whistle.cact> <clip.wav> [--threads n]");
    Console.Error.WriteLine(PeelCheck.Usage);
#if NEEDLE_EXPERIMENTAL_PEEL_RECOGNITION
    Console.Error.WriteLine(PeelRecognize.Usage);
#endif
    Console.Error.WriteLine("needle voice <needle3.cact> <whistle.cact> <tools.json> <clip.wav> [--threads n]");
    Console.Error.WriteLine("needle embed <needle3.cact> <text>");
    Console.Error.WriteLine("needle say <chotu-dir> <text> <out.wav> [--voice af_heart|af_heart:0.6,am_michael:0.4] [--lexicon <misaki-dir>] [--ipa] [--chunk 8] [--lookahead 8] [--drop-unknown] [--show-phonemes]");
    Console.Error.WriteLine("needle say-mesm <model.pdn5> <text> <out.wav> [--lexicon <us_neon.plx3|misaki-dir>] [--ipa] [--speed 1.0] [--show-phonemes]");
    Console.Error.WriteLine(BenchTts.Usage);
    Console.Error.WriteLine(BenchMesm.Usage);
    Console.Error.WriteLine(SpeechdMesm.Usage);
    Console.Error.WriteLine("needle generate <needle3.cact> <raw prompt> [tokens]");
    return 2;
}

static int Say(string modelDirectory, string text, string wavPath, string[] options)
{
    string? lexicon = null;
    var voiceSpec = "af_heart";
    var ipa = false;
    var show = false;
    var drop = false;
    int chunk = 8, lookahead = 8;
    for (var i = 0; i < options.Length; i++)
    {
        string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
        switch (options[i])
        {
            case "--voice": voiceSpec = Next(); break;
            case "--lexicon": lexicon = Next(); break;
            case "--ipa": ipa = true; break;
            case "--show-phonemes": show = true; break;
            case "--drop-unknown": drop = true; break;
            case "--chunk": chunk = int.Parse(Next()); break;
            case "--lookahead": lookahead = int.Parse(Next()); break;
            default: throw new ArgumentException($"unknown option {options[i]}");
        }
    }
    if (chunk < 1 || lookahead < 0) throw new ArgumentException("--chunk must be at least 1 and --lookahead at least 0");
    var load = Stopwatch.StartNew();
    using var tts = new TextToSpeech(modelDirectory, lexicon) { ChunkSize = chunk, Lookahead = lookahead, UnknownWords = drop ? UnknownWords.Drop : UnknownWords.Spell };
    var voice = tts.Voice(voiceSpec, out var gb);
    var loadMs = load.Elapsed.TotalMilliseconds;
    var g2p = Stopwatch.StartNew();
    var phonemes = ipa ? text : tts.Phonemize(text, gb);
    var g2pMs = g2p.Elapsed.TotalMilliseconds;
    if (show) Console.WriteLine(phonemes);
    var synth = Stopwatch.StartNew();
    var audio = tts.SpeakPhonemes(phonemes, voice);
    var synthMs = synth.Elapsed.TotalMilliseconds;
    Wav.Write(wavPath, audio, tts.SampleRate);
    var seconds = audio.Length / (double)tts.SampleRate;
    Console.Error.WriteLine($"{seconds:F2} s of audio in {synthMs:F1} ms ({seconds * 1000 / Math.Max(synthMs, 1e-3):F0}x real time, first run), phonemize {g2pMs:F1} ms (includes the lexicon load), load {loadMs:F1} ms -> {wavPath}");
    return 0;
}

static int SayMesm(string modelPath, string text, string wavPath, string[] options)
{
    string? lexicon = null;
    bool ipa = false;
    bool show = false;
    float speed = 1f;
    for (int i = 0; i < options.Length; i++)
    {
        string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
        switch (options[i])
        {
            case "--lexicon": lexicon = Next(); break;
            case "--ipa": ipa = true; break;
            case "--show-phonemes": show = true; break;
            case "--speed": speed = float.Parse(Next(), System.Globalization.CultureInfo.InvariantCulture); break;
            default: throw new ArgumentException($"unknown option {options[i]}");
        }
    }
    var load = Stopwatch.StartNew();
    using var model = MesmModel.Load(modelPath);
    double loadMs = load.Elapsed.TotalMilliseconds;
    var g2p = Stopwatch.StartNew();
    string phonemes = ipa ? text : BenchMesm.Phonemize(text, lexicon, modelPath);
    double g2pMs = g2p.Elapsed.TotalMilliseconds;
    if (show) Console.WriteLine(phonemes);
    int[] ids = MesmTokenizer.Encode(phonemes);
    using var stream = new MesmStream(model);
    var synth = Stopwatch.StartNew();
    float[] audio = stream.Synthesize(ids, speed, 1);
    double synthMs = synth.Elapsed.TotalMilliseconds;
    Wav.Write(wavPath, audio, MesmModel.SampleRate);
    double seconds = audio.Length / (double)MesmModel.SampleRate;
    Console.Error.WriteLine($"{seconds:F2} s of audio in {synthMs:F1} ms ({seconds * 1000 / Math.Max(synthMs, 1e-3):F0}x real time, first run), phonemize {g2pMs:F1} ms, load {loadMs:F1} ms -> {wavPath}");
    return 0;
}

static int Run(string modelPath, string toolsPath, string query, string[] rest)
{
    var repeat = rest.Length > 0 ? int.Parse(rest[0]) : 1;
    if (repeat < 1) throw new ArgumentException("repeat must be at least 1");
    var tools = File.ReadAllBytes(toolsPath);
    var queryBytes = System.Text.Encoding.UTF8.GetBytes(query);
    var output = new byte[16384];
    var load = Stopwatch.StartNew();
    using var model = Model.Open(modelPath);
    var openMs = load.Elapsed.TotalMilliseconds;
    var threads = int.Parse(Environment.GetEnvironmentVariable("NEEDLE_THREADS") ?? Math.Clamp(Environment.ProcessorCount / 2, 1, 8).ToString());
    using var caller = new ToolCaller(model, tools, threads: threads);
    var primeMs = load.Elapsed.TotalMilliseconds - openMs;
    Console.Error.WriteLine($"open={openMs:F1}ms prefix={caller.PrefixLength} tokens in {primeMs:F1}ms");
    Completion result = default;
    var totals = new List<double>();
    var perToken = new List<double>();
    for (var i = 0; i < repeat; i++)
    {
        result = caller.Complete(queryBytes, output, 256);
        var prefill = result.PrefillTicks * 1000.0 / Stopwatch.Frequency;
        var decode = result.DecodeTicks * 1000.0 / Stopwatch.Frequency;
        totals.Add(prefill + decode);
        perToken.Add(decode / Math.Max(1, result.GeneratedTokens));
        Console.Error.WriteLine($"query {i}: prefill {result.PromptTokens} tok {prefill:F2}ms | decode {result.GeneratedTokens} tok {decode:F2}ms = {decode / Math.Max(1, result.GeneratedTokens):F3}ms/tok ({result.GeneratedTokens * 1000.0 / decode:F0} tok/s) | total {prefill + decode:F2}ms");
    }
    totals.Sort();
    perToken.Sort();
    Console.Error.WriteLine($"summary: best {totals[0]:F2}ms median {totals[totals.Count / 2]:F2}ms | decode best {perToken[0]:F3}ms/tok ({1000.0 / perToken[0]:F0} tok/s) median {perToken[perToken.Count / 2]:F3}ms/tok");
    Console.WriteLine(System.Text.Encoding.UTF8.GetString(output, 0, result.Bytes));
    return 0;
}

static int Verify(string modelPath, string goldenDir)
{
    var ids = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(goldenDir, "ids.bin"))).ToArray();
    var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(goldenDir, "logits.bin"))).ToArray();
    using var model = Model.Open(modelPath);
    using var engine = new Engine(model, 512, 256);
    engine.Observer = (layer, stream) => CompareLayer(layer, stream, goldenDir, ids.Length);
    var watch = Stopwatch.StartNew();
    engine.Feed(ids);
    watch.Stop();
    var actual = engine.Logits;
    double dot = 0, na = 0, nb = 0, worst = 0;
    var argA = 0;
    var argB = 0;
    for (var i = 0; i < expected.Length; i++)
    {
        dot += actual[i] * expected[i];
        na += actual[i] * actual[i];
        nb += expected[i] * expected[i];
        worst = Math.Max(worst, Math.Abs(actual[i] - expected[i]));
        if (actual[i] > actual[argA]) argA = i;
        if (expected[i] > expected[argB]) argB = i;
    }
    Console.WriteLine($"tokens={ids.Length} ms={watch.Elapsed.TotalMilliseconds:F1} cosine={dot / Math.Sqrt(na * nb):F6} maxAbs={worst:F4} argmax={argA} expected={argB}");
    return argA == argB ? 0 : 1;
}

static void CompareLayer(int layer, ReadOnlySpan<float> stream, string goldenDir, int tokens)
{
    var name = layer < 0 ? "x0.bin" : $"stream{layer:D2}.bin";
    var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(goldenDir, name)));
    var lanes = layer < 0 ? 1 : 4;
    double dot = 0, na = 0, nb = 0, worst = 0;
    for (var t = 0; t < tokens; t++)
        for (var i = 0; i < lanes * 768; i++)
        {
            double a = stream[t * 3072 + i];
            double b = expected[t * lanes * 768 + i];
            dot += a * b; na += a * a; nb += b * b;
            worst = Math.Max(worst, Math.Abs(a - b));
        }
    Console.WriteLine($"layer {layer,2}: cosine={dot / Math.Sqrt(na * nb):F6} maxAbs={worst:F4} rms={Math.Sqrt(nb / (tokens * lanes * 768)):F3}");
}

static int Call(string modelPath, string toolsPath, string[] rest)
{
    var threads = int.Parse(Environment.GetEnvironmentVariable("NEEDLE_THREADS") ?? Math.Clamp(Environment.ProcessorCount / 2, 1, 8).ToString());
    var system = Environment.GetEnvironmentVariable("NEEDLE_SYSTEM");
    var autoDate = !rest.Contains("--no-date");
    var topK = int.MaxValue;
    string? prefixPath = null;
    var queries = new System.Collections.Generic.List<string>();
    for (var i = 0; i < rest.Length; i++)
    {
        if (rest[i] == "--prefix")
        {
            if (i + 1 >= rest.Length) { Console.Error.WriteLine("needle call: --prefix needs a file"); return 2; }
            prefixPath = rest[++i];
        }
        else if (rest[i] == "--retrieval")
        {
            if (i + 1 >= rest.Length || !int.TryParse(rest[++i], out topK) || topK < 1) { Console.Error.WriteLine("needle call: --retrieval needs a tool count of 1 or more"); return 2; }
        }
        else if (rest[i] != "--no-date" && rest[i] != "--no-retrieval") queries.Add(rest[i]);
    }
    if (prefixPath != null && autoDate) { Console.Error.WriteLine("needle call: --prefix requires --no-date (primed prefixes bake AutoDate=false)"); return 2; }
    byte[]? prefix = null;
    if (prefixPath != null)
    {
        try { prefix = File.ReadAllBytes(prefixPath); }
        catch (Exception e) { Console.Error.WriteLine($"cannot read prefix {prefixPath}: {e.Message}"); return 1; }
    }
    using var model = Model.Open(modelPath);
    var started = Stopwatch.GetTimestamp();
    var toolsJson = File.ReadAllText(toolsPath);
    var options = new NeedleOptions { Threads = threads, System = system, AutoDate = autoDate, RetrievalTopK = topK };
    using var session = prefix != null
        ? new NeedleSession(model, toolsJson, prefix, options)
        : new NeedleSession(model, toolsJson, options);
    Console.Error.WriteLine($"ready in {(Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency:F1} ms, prefix {session.ContextUsed} tokens{(prefix != null ? " (primed file)" : "")}");
    foreach (var query in queries)
    {
        var result = query.StartsWith("tool:") ? session.CompleteWithToolResult(query[5..]) : session.Complete(query);
        Console.WriteLine(result.ToJson());
        if (Environment.GetEnvironmentVariable("NEEDLE_DEBUG") != null) Console.Error.WriteLine($"  head {result.HeadConfidence:F3} decode {result.DecodeConfidence:F3}");
    }
    return 0;
}

static int Transcribe(string modelPath, string wavPath, string[] options)
{
    var threads = int.Parse(Environment.GetEnvironmentVariable("NEEDLE_THREADS") ?? Math.Clamp(Environment.ProcessorCount / 2, 1, 8).ToString());
    string? language = null;
    var words = false;
    var repeat = 1;
    var keywords = new List<string>();
    for (var i = 0; i < options.Length; i++)
    {
        string Next() => i + 1 < options.Length ? options[++i] : throw new ArgumentException($"{options[i]} needs a value");
        switch (options[i])
        {
            case "--language": language = Next(); break;
            case "--words": words = true; break;
            case "--repeat": repeat = int.Parse(Next()); break;
            case "--threads": threads = int.Parse(Next()); break;
            case "--keywords": keywords.AddRange(Next().Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)); break;
        }
    }
    if (repeat < 1) throw new ArgumentException("--repeat must be at least 1");
    var pcm = Wav.Read(wavPath);
    using var model = Model.Open(modelPath);
    var load = Stopwatch.GetTimestamp();
    using var whistle = new Whistle(model, threads);
    Console.Error.WriteLine($"ready in {(Stopwatch.GetTimestamp() - load) * 1000.0 / Stopwatch.Frequency:F1} ms, audio {pcm.Length / 16000.0:F1} s");
    Transcription result = null!;
    for (var i = 0; i < repeat; i++)
    {
        var started = Stopwatch.GetTimestamp();
        result = whistle.Transcribe(pcm, language, keywords, words);
        Console.Error.WriteLine($"pass {i}: {(Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency:F1} ms (encode {result.EncodeMs:F1}, ttft {result.TimeToFirstTokenMs:F1}, {result.DecodeTps:F0} tok/s)");
    }
    Console.WriteLine($"[{result.Language ?? "none"}] {result.Text}");
    if (result.Words != null)
        foreach (var w in result.Words) Console.WriteLine($"  {w.Start,6:F2} - {w.End,5:F2}  {w.Text,-18} {w.Probability:F2}");
    return 0;
}

static int ParseThreadsOption(string[] options)
{
    var threads = int.Parse(Environment.GetEnvironmentVariable("NEEDLE_THREADS") ?? Math.Clamp(Environment.ProcessorCount / 2, 1, 8).ToString());
    for (var i = 0; i < options.Length; i++)
        if (options[i] == "--threads" && i + 1 < options.Length) threads = int.Parse(options[++i]);
    return threads;
}

static int StreamClip(string modelPath, string wavPath, string[] options)
{
    var threads = ParseThreadsOption(options);
    var pcm = Wav.Read(wavPath);
    using var model = Model.Open(modelPath);
    using var whistle = new Whistle(model, threads);
    var stream = whistle.Stream();
    var committed = new List<string>();
    for (var at = 0; at < pcm.Length; at += 16000)
    {
        var step = stream.Process(pcm.AsSpan(at, Math.Min(16000, pcm.Length - at)));
        if (step.Text.Length > 0) committed.Add(step.Text);
        Console.WriteLine($"{step.Received,5:F1}s  pass {step.PassMs,5:F0} ms  | {string.Join(" ", committed)} \u001b[90m{step.Pending}\u001b[0m");
    }
    var tail = stream.Stop();
    if (tail.Text.Length > 0) committed.Add(tail.Text);
    Console.WriteLine($"final [{tail.Language}]: {string.Join(" ", committed)}");
    return 0;
}

static int Voice(string needlePath, string whistlePath, string toolsPath, string wavPath, string[] options)
{
    var threads = ParseThreadsOption(options);
    using var needle = Model.Open(needlePath);
    using var whistle = Model.Open(whistlePath);
    using var voice = new VoiceSession(needle, whistle, File.ReadAllText(toolsPath), new NeedleOptions { Threads = threads });
    var pcm = Wav.Read(wavPath);
    var started = Stopwatch.GetTimestamp();
    var result = voice.Complete(pcm);
    Console.Error.WriteLine($"audio {pcm.Length / 16000.0:F1} s -> tool call in {(Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency:F1} ms");
    Console.WriteLine(result.ToJson());
    return 0;
}

static int EmbedText(string modelPath, string text)
{
    using var model = Model.Open(modelPath);
    using var session = new NeedleSession(model, "[]", new NeedleOptions { Threads = 4 });
    var vector = session.Embed(text);
    Console.WriteLine($"{vector.Length} floats, first: {string.Join(" ", vector.Take(6).Select(v => v.ToString("F4")))}");
    return 0;
}

static int Generate(string modelPath, string text, int count)
{
    using var model = Model.Open(modelPath);
    using var engine = new Engine(model, 2048, 64, 4);
    using var tokenizer = new Tokenizer(model, 1 << 16);
    var bytes = System.Text.Encoding.UTF8.GetBytes(text.Replace("\\n", "\n"));
    var ids = new int[bytes.Length + 8];
    ids[0] = tokenizer.BeginId;
    var n = 1 + tokenizer.Encode(bytes, ids.AsSpan(1));
    engine.Feed(ids.AsSpan(0, n));
    var piece = new byte[64];
    var output = new System.Text.StringBuilder();
    for (var i = 0; i < count; i++)
    {
        var next = engine.Greedy();
        if (tokenizer.IsStop(next)) break;
        output.Append(System.Text.Encoding.UTF8.GetString(piece, 0, tokenizer.Append(next, piece, i == 0)));
        engine.Feed(new[] { next });
    }
    Console.WriteLine(output.ToString());
    return 0;
}

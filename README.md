# needle-cs

[![CI](https://github.com/IAFahim/needle-cs/actions/workflows/ci.yml/badge.svg)](https://github.com/IAFahim/needle-cs/actions/workflows/ci.yml)

Local C# inference engine with allocation-free hot-path APIs for [Needle 3](https://huggingface.co/Cactus-Compute/needle3) (tool calling, extraction, retrieval, embeddings) and [Whistle](https://huggingface.co/Cactus-Compute/whistle) (speech-to-text).

Reads `.cact` model files directly in place with AVX2, ARM64 NEON (SDOT with a widening fallback for CPUs without FEAT_DotProd), and portable scalar backends, selected at runtime per core. Supports NativeAOT, standard .NET (`net10.0`), `netstandard2.1`, and Unity/Burst.

## Status and upstream compatibility

[Needle 3](https://huggingface.co/Cactus-Compute/needle3) is the model. [Cactus 4.x](https://github.com/cactus-compute/cactus) is the upstream runtime family. The [4.x behavior and API port](https://github.com/IAFahim/needle-cs/pull/78) is on `master`; it does not require upgrading the weights or installing the Cactus Python package for C# inference. This is a C# implementation of selected runtime behavior, not a drop-in replacement for the Python package or the `cactus_*` C ABI.

| Area | What is available |
|---|---|
| Tool calls | Triggers, argument repair, grounding checks, and confidence-based refusal. The [4.x API guide](docs/design/native-api-4x.md#11-what-is-built-phases-1-to-3-and-speech-from-phase-4) covers `NeedleModel`, `NeedleAgent`, generated `[Tools]` interfaces, and streamed turns. |
| Allocation | The struct-handle APIs offer allocation-free warm paths; the object-returning examples below are a separate convenience API. See the allocation gates under [Benchmarking](#benchmarking) rather than assuming every path allocates nothing. |
| Platforms | The [.NET CI matrix](https://github.com/IAFahim/needle-cs/actions/workflows/ci.yml) exercises Linux, Windows, and macOS. [Unity CI](https://github.com/IAFahim/needle-cs/actions/workflows/unity.yml) is a separate gate. |
| Speech | Whistle supports transcription, streaming, and voice-to-tool calls. [Known beam-search variance](https://github.com/IAFahim/needle-cs/issues/85) remains open; text acceptance scores are not evidence of speech parity. |

[Current Cactus reference](https://github.com/IAFahim/needle-cs/actions/workflows/cactus-current.yml) checks the latest stable Python release daily and records the native engine it actually ships. Run the workflow manually for the exact acceptance and interleaved game benchmarks on Linux x64 and ARM64. The checked-in lock still preserves a historical comparison. Neither path changes the model files used by the C# package.

The roadmap lives in [plan.md](plan.md), and every work item is a GitHub issue. Start at the tracking issue [#31](https://github.com/IAFahim/needle-cs/issues/31).

## Try it in two minutes

```sh
tools/fetch.sh
dotnet publish src/Needle.Cli -c Release -o out/aot
```

```sh
NEEDLE_THREADS=4 out/aot/needle call ref/hf/needle3.cact tools/tools.json "what's it like in Lagos right now?" "set a timer for 12 minutes and play some Miles Davis"
```

```sh
NEEDLE_THREADS=4 out/aot/needle run ref/hf/needle3.cact tools/tools.json "what's it like in Lagos right now?" 20
```

The first command prints one JSON result per query: the chosen tools, their arguments, the model's reasoning and a confidence score. The second repeats a query and reports prefill and decode timings. Voice works the same way: `out/aot/needle voice ref/hf/needle3.cact ref/hf/whistle/whistle.cact tools/tools.json ref/audio/record.wav`.

These steps need no golden fixtures. Only `dotnet test` does.

## Features

- **Needle 3 Tool Calling:** Schema-driven byte-level pushdown automaton grammar constraint, multi-turn sessions, confidence scoring, optional top-K tool retrieval (off by default), structured extraction, and 3072-d embeddings.
- **Whistle Speech-to-Text:** 16 kHz WAV resampling, language detection/forcing, keyword biasing, DTW word timestamps, long-audio windowing, streaming, and direct audio-to-tool-call (`VoiceSession`).
- **Portable & Embeddable:** Full scalar fallback for platforms without SIMD, `Model.FromBytes` for platforms without `mmap`, dedicated-thread `Task` wrappers (`NeedleService`, `SpeechService`), and automatic placement of worker threads on the fastest physical cores (Linux; `NEEDLE_PIN=0` disables, `NEEDLE_NODP=1` forces the NEON widening-fallback tier).

### Using it in a game

[`samples/SquadCommander`](samples/SquadCommander) is a 60 Hz game loop where the player gives a squad free-form orders ("move to 120, 45", "switch to wedge formation", "give 3 potions to Lyra"). The model runs on `NeedleHost`'s own thread; the game thread only submits a query, polls for the reply and applies a typed command. The program measures exactly that surface and fails if it allocates or costs a visible slice of a frame:

```sh
tools/fetch.sh
dotnet run -c Release --project samples/SquadCommander
```

```
game-thread needle cost: median 0.0001 ms, p99 0.0073 ms, worst 0.4010 ms (budget 1 ms at p99)
game-thread allocations: 0 bytes in needle calls
order latency          : median 3 frames (50 ms)
```

The same code as a Unity `MonoBehaviour` (no ECS, no Burst needed) is the **Squad commander** sample of the `com.needle.inference` package (Package Manager, Samples). Three things worth knowing:

- Describe your commands as an interface with `[NeedleTools]`; the source generator produces the schema, the grammar and a blittable command struct. Short parameter descriptions (`[Param]`) noticeably raise confidence, and `[Arg(Min = 0, Max = 100)]` puts limits in the schema that repair enforces; mark values the game works out itself (coordinates, target ids) `[Arg(Inferred = true)]` so the grounding gate does not refuse them.
- Set `HostOptions.StatelessQueries = true` when each order is independent (almost always in a game). Otherwise every query continues the previous conversation and confidence decays.
- Replies below `NeedleOptions.RefuseBelow` arrive as `Refused` but still carry their calls. Ask the player to rephrase instead of acting on them.

### Unmanaged channel (game thread → worker, Burst-callable)

`NeedleChannel` uses two bounded MPMC rings over unmanaged memory with blittable UTF-8 payloads, monotonic tickets, and per-ticket cancellation. Submit and receive use pointer math and atomics without managed allocation, so Burst jobs can hand off work to `NeedleHost`'s inference thread. A suspended producer holding the next slot delays later reads until it publishes. A suspended consumer holding a slot delays its reuse until it releases it. Try operations return `false` while the slot they need is unavailable.

If your game sends **one independent order at a time** through the untyped JSON host (`host.Start`), set `StatelessQueries = true` and `MaxBatchSize = 1`. This skips the default sixteen-lane batch pool at startup; it does not change the inference thread count. If several NPCs can have requests pending together, keep batching enabled so eligible queries can decode together. Typed hosts (`StartTyped`) already skip this batch pool. [Standalone startup measurements](https://github.com/IAFahim/needle-cs/issues/87#issuecomment-7599570745).

```csharp
using var host = new NeedleHost();
var channel = host.Start(new HostOptions
{
    ModelPath = "needle3.cact", ToolsJson = tools,
    StatelessQueries = true, MaxBatchSize = 1
});
channel.TrySubmitQuery("set a timer for 12 minutes"u8, out var ticket);
// later, e.g. next frame:
if (channel.TryReceive(out var reply) && reply.Ticket == ticket)
    Handle(reply); // reply.Calls / reply.Response are fixed-size UTF-8 buffers
host.Cancel(ticket); // cooperative cancellation per ticket
```

## Quick Start

### Minimal Example

```csharp
using Needle;

const string tools = """
[{"name":"set_timer","description":"Set a countdown timer.",
  "parameters":{"type":"object","properties":{"minutes":{"type":"integer"}},"required":["minutes"]}}]
""";

using var model = Model.Open("needle3.cact");
using var session = new NeedleSession(model, tools, new NeedleOptions { Threads = 4 });

var result = session.Complete("set a timer for 12 minutes");
foreach (var call in result.FunctionCalls)
    Console.WriteLine($"{call.Name} {call.ArgumentsJson}");   // set_timer {"minutes":12}
```

### Tool Calling (multi-turn)

```csharp
using var model = Model.Open("needle3.cact");
using var session = new NeedleSession(model, toolsJson, new NeedleOptions { Threads = 4 });

var result = session.Complete("set a timer for 12 minutes and play some Miles Davis");
foreach (var call in result.FunctionCalls)
    Console.WriteLine($"{call.Name} {call.ArgumentsJson}");

var followUp = session.CompleteWithToolResult("{\"status\":\"ok\"}");
Console.WriteLine(followUp.Response);
```

### Threading in a game

```csharp
var options = new NeedleOptions { Threading = ThreadPolicy.Game.WithThreads(3) };
using var session = new NeedleSession(model, toolsJson, options);
session.Pause();
session.Resume();
```

Creating a session never changes the affinity or priority of the thread that creates it. Worker threads park shortly after finishing work (about 300 microseconds by default, 50 for `ThreadPolicy.Game`) and `Pause()` makes calls run inline on the caller while the workers sleep.

The Unity samples (`SquadCommander`, `NpcSample`, `VoiceSample`) default to `ThreadPolicy.Game` with automatic threads — half the logical cores capped at 4 (4 where the box has headroom, 2 on a 4-core laptop), overridable per sample in the Inspector. BelowNormal priority plus the 50 µs park is what keeps workers off the main thread's core: measured Editor frame cost is 2–3 µs median, under 11 µs at p99, identical at 2 and 4 threads. In the Editor, `NEEDLE_PIN=0` additionally disables core pinning for `Default`-policy sessions. Details and the measurement method are in `unity/com.needle.inference/Documentation~/thread-budget.md`.

```csharp
var budgeted = new NeedleOptions { Threading = ThreadPolicy.Game.WithThreads(3), FrameBudget = FrameBudget.FromMilliseconds(4) };
```

`FrameBudget` caps the decode work of one call by token count, by milliseconds, or both; an over-budget call fails with `FrameBudgetExceeded` and leaves the session ready for the next frame. Prefill and tool shortlisting run uncapped.

### Speech-to-Text & Voice-to-Tool

```csharp
using var speech = Model.Open("whistle.cact");
using var whistle = new Whistle(speech, threads: 4);

var pcm = Wav.Read("clip.wav");
var transcript = whistle.Transcribe(pcm, keywords: new[] { "Omeprazole" }, wordTimestamps: true);

using var voice = new VoiceSession(model, speech, toolsJson);
var voiceCall = voice.Complete(pcm);
```

### Validate a local Peel Listen 1 pack

The CLI can verify an explicitly installed [Peel Listen 1](https://huggingface.co/BananaPeelLabs/peel-listen-1/tree/e0b0d515b74bdc63f7ca8dd63a95493038d35392/71mb) 71mb INT8 pack before further integration:

```sh
needle peel-check /path/to/local/71mb
```

The command requires the pinned `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and `tokens.txt` from revision `e0b0d515b74bdc63f7ca8dd63a95493038d35392`. It checks file lengths and SHA-256 identities, parses the bounded local initializer payloads, verifies token IDs, and reports the counts. Missing, truncated, modified or other model variants fail with a nonzero exit code. No files are downloaded, produced or rewritten. This command is validation only and never runs speech recognition. The default `transcribe` and `VoiceSession` paths still use Whistle; the separate experimental Peel recognition command requires the explicit opt-in build below. Keep the original model license and attribution with externally installed assets.

### Experimental offline Peel recognition (opt-in development build)

The default CLI remains unchanged. An explicitly enabled, experimental managed build can test the pinned local 71mb model with the separate greedy command:

```sh
dotnet build src/Needle.Cli -c Release -p:PublishAot=false -p:EnableExperimentalPeelRecognition=true
dotnet src/Needle.Cli/bin/Release/net10.0/needle.dll peel-recognize /path/to/local/71mb clip.wav --wav
dotnet src/Needle.Cli/bin/Release/net10.0/needle.dll peel-recognize /path/to/local/71mb clip.f32 --pcm-f32le
```

The experimental command accepts strict mono PCM16 RIFF/WAVE at 16 kHz (bounded LIST/JUNK metadata only), or normalized little-endian float32 mono PCM at 16 kHz. It accepts 1,360–480,000 samples, with no resampling or streaming. It uses the same pinned original local ONNX files and token table; no model data is distributed or downloaded. It emits one JSON object after a complete successful request, with the raw model token text, an independently defined local punctuation/case display, and token IDs, zero-based local encoder frames and seconds on the 40 ms frame lattice. Local frame times are not word or absolute alignment. Invalid input, failed authentication, inference errors and cooperative cancellation produce no successful output. Whistle, VoiceSession and default builds do not use this command.

This experimental path is not a released or performance-qualified provider. Keep all upstream source and model notices; native AOT, Unity, physical CPU and wider recognition quality are separate gates.

### Text-to-Speech

`TextToSpeech` speaks English with [Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3), a 0.8M-parameter streaming model with 8 built-in voices, 24 kHz output and voice blending. The network, vocoder and English phonemizer (a C# port of [misaki](https://github.com/hexgrad/misaki)) run natively in C#: no onnxruntime, no Python, no espeak, and no managed allocation per streaming step.

```csharp
using var tts = new TextToSpeech("ref/chotu");                 // reads the lexicons from ref/misaki
float[] audio = tts.Speak("Hello there, traveller!", "af_heart");
Wav.Write("hello.wav", audio, tts.SampleRate);

var voice = tts.Voice("af_bella:0.6,am_michael:0.4", out var british);  // weighted blend
using var stream = tts.Stream(voice, british);
foreach (var fragment in llmTokens) stream.Push(fragment, samples => player.Enqueue(samples));
stream.Finish(samples => player.Enqueue(samples));
```

Text pushed into a `SpeakStream` is spoken as soon as a clause is complete, in steps of 8 phonemes with 8 phonemes of lookahead (`ChunkSize`, `Lookahead`). For full control, `ChotuStream.Step` takes phoneme ids and writes audio into your buffer. Words missing from the lexicon are spelled letter by letter by default; `UnknownWords.Drop` skips them, which is what misaki does without its neural fallback.

```sh
needle say ref/chotu "The voice you are hearing fits inside four megabytes." out.wav --voice bf_emma
needle bench-tts ref/chotu --reps 20
```

#### Mesm-TTS v5.9

`MesmModel`, `MesmStream`, `MesmSpeechBackend`, and standalone `Plx3Lexicon` run [Mesm-TTS v5.9](https://huggingface.co/mesmertech/mesm-tts) (`v59_hq.pdn5` 1.32 MB weights, `v59_turbo.pdn5` 0.95 MB weights, Apache-2.0) natively in C# with zero managed allocations on the warm hot path, `Avx512Bw` / `AvxVnni` / `Avx2` / `NeonDot` / `Neon` / `Scalar` dispatch, and an incremental per-layer streaming cache (`STEP = 48`).

```sh
needle say-mesm v59_hq.pdn5 "Mesm TTS runs natively in C#." out.wav --lexicon us_neon.plx3
needle bench-mesm v59_hq.pdn5 --lexicon us_neon.plx3 --reps 20
```

For Linux desktops (including Firefox Read Aloud via Speech Dispatcher), [`tools/speechd/`](tools/speechd/) provides persistent user-space setup for both the native `needle speechd` module (`--native`, Heart & Heart-Turbo) and the Node.js `sd_mesm.mjs` module (`--node`, 11 voices), streaming 24 kHz mono `f32le` PCM to `pw-play` with `paplay` fallback. Weights are downloaded at install time and are never committed to this repository.

## Performance

### Latest tested comparator: Cactus 4.2.2

The [same-input Cactus 4.2.2 comparison](https://github.com/IAFahim/needle-cs/actions/runs/48289877962) used the unchanged pinned Needle 3 weights, 192 text cases, and four threads:

| Hosted Linux | needle-cs | Cactus 4.1.0 | Cactus 4.2.2 |
|---|---:|---:|---:|
| x64 | 180/192 | 177/192 | 178/192 |
| ARM64 | 179/192 | 177/192 | 179/192 |

These totals hide different failing cases. Needle-CS passed 2 of 6 complete suites on each host; Cactus 4.2.2 passed none under this harness's critical-case rule. The latency run completed, but no prompts met its all-engine same-output and same-token-count rule, so those timings are not a matched-work speed claim. Whistle and Unity are not covered by this comparison.

### Previous 4.1.0 comparison

The [4.x acceptance run](https://github.com/IAFahim/needle-cs/actions/runs/46012876375) tested six tool-call suites: needle-cs scored 180/192 on both Linux x64 and ARM64; the pinned upstream engine scored 177/192 on x64 and 176/192 on ARM64. This was a tool-call comparison, not blanket parity.

The [historical 4.1.0 timing run](https://github.com/IAFahim/needle-cs/actions/runs/46012876089) used pinned `libcactus` 4.1.0. For the four-thread game workload, the mean of each completed prompt’s best of five was 51.7 vs 114.2 ms on x64 and 79.2 vs 85.1 ms on ARM64 (needle-cs vs upstream). On both hosts, 0 of 10 game prompts met the all-engine same-calls and same-token-count rule. These raw same-input timings are not matched-work speedups or Unity measurements.

### Historical 3.3.3 baseline

Measured on a 4-core Sapphire Rapids VM, NativeAOT, 4 threads, "what's it like in Lagos right now?" with the three-tool test set:

| Engine | Per call | Decode |
|---|---|---|
| needle-cs | 73-84 ms | 1.37-1.55 ms/token |
| Upstream `libneedle3.so` 3.3.3 | 95-129 ms | about 1.75 ms/token |

The 4-thread numbers include the faster Hadamard MLP (W12). The detailed profile and the plan to reach 25 ms per call are in [plan.md](plan.md).

### Text-to-speech

One core of a 2.3 GHz Xeon (AVX-512), `taskset -c 0`, chunk 8 and lookahead 8, the same 294 phonemes (16.7 seconds of speech) for every row, NativeAOT, best of 20, interleaved with ONNX Runtime 1.32.0 running the author's streaming loop with one intra-op thread (best of 7).

| Engine | Real time factor | Faster than real time | First audio |
|---|---|---|---|
| ONNX Runtime, fp32 model | 0.0118 | 85x | 6.7 ms |
| ONNX Runtime, int8 model | 0.0121 | 83x | 6.9 ms |
| needle-cs, AVX-512 | 0.0041 | 245x | 2.2 ms |
| needle-cs, AVX2 (`NEEDLE_NOEVEX=1`) | 0.0050 | 200x | 2.8 ms |
| needle-cs, 128-bit path (NEON layout) | 0.0085 | 118x | 4.9 ms |
| needle-cs, scalar (`NEEDLE_SCALAR=1`) | 0.097 | 10x | 61 ms |

The C# engine reproduces onnxruntime's fp32 audio at 57 to 68 dB signal-to-noise ratio on every path, with the same frame count and durations. `SpeechSynthesisTests` holds it to at least 50 dB on five golden cases. The weights take 3.6 MB, and the whole `bench-tts` process peaks at 24 MB of resident memory.

#### Mesm-TTS v5.9 vs Node 26 WASM vs Chotu-TTS (Ryzen 5 8500G)

NativeAOT (`Avx512Bw` tier, `0 B` managed allocation per warm rep) interleaved across 3 rounds of 20 reps against Node 26 `pdn_v5_r.wasm` (Relaxed SIMD) on identical phoneme IDs, and Chotu-TTS v0.3 (`Vector512`) on `BenchTts.DefaultText`:

| Engine / Case | Audio | Best | Median | Speed | First chunk | Warm alloc |
|---|---:|---:|---:|---:|---:|---:|
| Mesm `v59_hq` NativeAOT (`short_4s`) | 4.17 s | 4.74 ms | 5.81 ms | 882x RT | 1.86 ms | 0 B |
| Mesm `v59_hq` Node 26 `pdn_v5_r.wasm` (`short_4s`) | 4.17 s | 5.78 ms | 6.30 ms | 723x RT | 1.73 ms | — |
| Mesm `v59_hq` NativeAOT (`passage_16s`) | 15.68 s | 18.04 ms | 18.76 ms | 869x RT | 5.71 ms | 0 B |
| Mesm `v59_hq` Node 26 `pdn_v5_r.wasm` (`passage_16s`) | 15.62 s | 21.06 ms | 23.28 ms | 742x RT | 4.32 ms | — |
| Mesm `v59_turbo` NativeAOT (`short_4s`) | 4.17 s | 3.96 ms | 4.42 ms | 1054x RT | 1.52 ms | 0 B |
| Mesm `v59_turbo` Node 26 `pdn_v5_r.wasm` (`short_4s`) | 4.15 s | 3.96 ms | 4.06 ms | 1048x RT | 1.21 ms | — |
| Mesm `v59_turbo` NativeAOT (`passage_16s`) | 15.93 s | 15.03 ms | 17.27 ms | 1060x RT | 4.69 ms | 0 B |
| Mesm `v59_turbo` Node 26 `pdn_v5_r.wasm` (`passage_16s`) | 15.82 s | 14.70 ms | 15.81 ms | 1076x RT | 3.28 ms | — |
| Mesm `v59_hq` NativeAOT (`DefaultText`) | 17.43 s | 20.04 ms | 25.21 ms | 870x RT | 6.24 ms | 0 B |
| Mesm `v59_turbo` NativeAOT (`DefaultText`) | 17.77 s | 19.11 ms | 22.28 ms | 930x RT | 5.13 ms | 0 B |
| Chotu-TTS v0.3 NativeAOT (`DefaultText`) | 16.69 s | 55.36 ms | 55.36 ms | 301x RT | 1.96 ms | 0 B |

### Reference numbers on an i9-14900K, NativeAOT

| Workload | Latency / Speed | Peak RSS (Private) |
|---|---|---|
| Tool calling, 19-prompt / 56-token decode (8 threads) | ~46 ms / query (1365 tok/s decode) | 56 MB (16 MB) |
| Whistle 20s clip (8 threads) | ~60 ms (3900 tok/s decode) | 54 MB (32 MB) |
| Voice-to-tool (4.5s clip) | ~65 ms | 90 MB (34 MB) |

The full parity suite (golden logits, greedy decode, tokenizer) passes on AVX2, NEON (both dot-product tiers, validated under qemu-aarch64), and scalar.

ARM tiers: the NEON backend runs an SDOT (`Dp`) path where FEAT_DotProd exists and a widening fallback (`NEEDLE_NODP=1`) elsewhere; both tiers are validated under qemu-aarch64 (`NeonTests`, including a history-backed `Taps3` check matching production use). .NET 10 exposes `AdvSimd`/`Dp`/`Rdm` but no i8mm class (`SMMLA`/`USMMLA`/`USDOT`), so an i8mm tier is blocked on the runtime. `Sve`/`Sve2` exist but are experimental (`SYSLIB5003`) with no int8 matrix path, and 128-bit SVE2 is roughly NEON-width on target Android cores, so there is deliberately no SVE2 path.

## Build & Test

Requirements: the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) (the 8.0 SDK fails with `NETSDK1045`), Python 3 with `numpy` and `sentencepiece`, and `curl`.

```sh
# 1. Fetch the pinned model, tokenizer, upstream wheel, Whistle and audio clips into ref/ (SHA-256 checked against tools/ref.lock)
tools/fetch.sh

# 2. Generate the golden fixtures (numpy reference forward pass)
pip install numpy sentencepiece soxr
python3 tools/golden.py               # about 15 CPU minutes
python3 tools/golden_confidence.py    # needs the output of golden.py; takes seconds
python3 tools/golden_whistle.py       # Whistle stage goldens; soxr resamples the 48 kHz clips; takes seconds
pip install onnxruntime
python3 tools/golden_tts.py           # text-to-speech goldens from onnxruntime; takes seconds

# 3. Run the test suite
dotnet test tests/Needle.Tests -c Release
NEEDLE_SCALAR=1 dotnet test tests/Needle.Tests -c Release
```

The greedy decode budget is `DECODE_BUDGET` in `tools/golden.py` (`python3 tools/golden.py 64` overrides it). The script records the budget it used in `ref/golden/golden.json` and `ParityTests.GenerationMatchesReferenceGreedyDecode` decodes exactly that many tokens, so the fixture and the test cannot drift. It also records the SHA-256 of the model it used, and the tests fail with "fixtures were generated from a different model" if the loaded model differs. To adopt a newer upstream model on purpose, follow "Refreshing the upstream model" in [CONTRIBUTING.md](CONTRIBUTING.md).

The Whistle stage goldens come from a second numpy reference, `tools/golden_whistle.py`. It reads `whistle.cact` and the clips in `ref/audio`, and writes the log-mel features, stem output, encoder layers, encoder output, cross-attention memory and the first decoder logits to `ref/golden/whistle/<clip>/`. `WhistleStageTests` compares the C# stages against them. It needs `pip install numpy sentencepiece soxr` (soxr resamples the 48 kHz clips) and takes seconds. These fixtures check encoder and decoder stages, not identical transcripts across engines. See [#38](https://github.com/IAFahim/needle-cs/issues/38) and [#85](https://github.com/IAFahim/needle-cs/issues/85) for known transcript differences and beam-search variance.

```bash
python3 tools/golden_whistle.py
```


```sh
# Build NativeAOT CLI
dotnet publish src/Needle.Cli -c Release

# Build the standalone netstandard2.1 library
dotnet build src/Needle -f netstandard2.1 -c Release
```

### Unity package

**0.2.1 is the first source release of `com.needle.inference`.** In Unity 7 Package Manager, select **Install package from disk** and choose `unity/com.needle.inference/package.json`. For a Git dependency, use **Install package from git URL** with `https://github.com/IAFahim/needle-cs.git?path=/unity/com.needle.inference` and append `#` followed by the full commit SHA that contains 0.2.1.

When upgrading from 0.2.0, update the existing dependency and remove any copies of the old runtime plugins from your project. In each custom asmdef that uses the model, session, host or speech APIs, add **Needle.Inference** under **Assembly Definition References**. Remove `Needle.Inference.dll` from **Assembly References** (the JSON field is `precompiledReferences`). Keep any other references. Assemblies using ECS or the loader also need `Needle.Unity`. Code calling the Burst installer directly needs `Needle.Kernels.Burst`.

```json
{
  "name": "Game.Inference",
  "references": ["Needle.Inference"]
}
```


Unity 7 (7000.0.0a23 or newer with .NET 10 references) compiles `Needle.Inference` from the package. Edit the engine under `src/Needle`. The package mirror lives in `Runtime/Inference/Core`, with CoreCLR installation in `Runtime/Inference/Host` and Burst kernels in `Runtime/Kernels`. Commit the refreshed sources and Unity-imported metadata together.

```sh
tools/sync-unity.sh            # update the engine mirror
tools/sync-unity.sh --check    # detect missing, changed or extra files
tools/pack-unity.sh            # also rebuild the Roslyn generator after generator edits
tools/pack-unity.sh --check    # check the mirror and generator stamp
tools/unity-ci.sh source       # compile both backends with the selected Editor SDK and analyzers
tools/test-unity-source.sh     # full package CoreCLR suite and managed portable parity with fixtures
```

The package's Unity Test Framework tests (EditMode, PlayMode, the Editor and player benches, and a clean Git-URL-style import) run with `tools/unity-ci.sh` on any machine with Unity 7, and in the `Unity` workflow on a self-hosted runner. How to run them and set up the runner: [testing-and-ci.md](unity/com.needle.inference/Documentation~/testing-and-ci.md).

### Export a Unity Agent to .NET

Create a Model, Tool Set and Agent under **Assets > Create > Needle**. Give the Model a plain file name such as `needle3.cact`. Assign the Model and Tool Set to the Agent. Select that Agent in the Project window and choose **Needle > Export Agent JSON...**. Pick a new `.json` file. With the optional Studio Editor tools installed, **Studio > Export JSON...** offers **Needle Agent** and writes `agent.json` in a new `com.needle.inference` folder under the parent you choose. Both actions refuse overwrites.

The [version 1 example](unity/com.needle.inference/Documentation~/agent.json) contains the model file name, `prefault` and `expectedBytes` (-1 accepts any size). It includes the authored `persona`, `unsureLine` and active `tools` schema with original names and parameter order. A JSON tool file takes precedence over the Inspector list. Treat this text as public game content. Remove provider metadata, URLs and local paths before export. The exporter checks for common credential fields. Review free text for secrets before sharing. Supply weights, credentials and scene callbacks separately.

Map the model name to a trusted local file and check its size before calling `NeedleModel.Open`. Pass the raw `tools` JSON to the model's `Agent` method with `AgentOptions`. Use `threads` for the game thread policy, invert `remember` for stateless mode and map zero `refuseBelow` to -1 to disable refusal. Use `think` to select default or disabled reasoning, `knowsTheDate` for automatic date insertion and `onlyBestTools` for retrieval (0 shows all tools). Call `SetSystem` with the persona before the optional `warmUp` step. Use the unsure line for refused calls. Bind tool and argument names to actions in your own host.

Run `dotnet test tests/Needle.Tests -c Release -m:1 --filter FullyQualifiedName~AgentExportTests` for the [model-free example](tests/Needle.Tests/AgentExportTests.cs). It checks the settings and feeds accepted and rejected calls to Needle's grammar. The Unity EditMode test compares the export with the same file byte for byte.

## Licensing and model files

- **Source code:** [Apache License 2.0](LICENSE).
- **Model weights are not in this repository.** `needle3.cact` and `whistle.cact` come from the [Needle 3](https://huggingface.co/Cactus-Compute/needle3) and [Whistle](https://huggingface.co/Cactus-Compute/whistle) Hugging Face repositories, whose model cards declare `license: apache-2.0`. `tools/fetch.sh` downloads them into `ref/`, which is git-ignored. Machines that cannot reach Hugging Face can take the same bytes from the [models-2026-12-07](https://github.com/IAFahim/needle-cs/releases/tag/models-2026-12-07) release and check them against `tools/ref.lock`.
- **Text-to-speech files are not in this repository either.** The Chotu-TTS model and voices come from [KingNish/Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) and the English lexicons from [misaki](https://github.com/hexgrad/misaki), both Apache-2.0. `tools/fetch.sh` downloads them into `ref/chotu` and `ref/misaki`.
- **Game builds that ship the weights** must comply with the Apache License 2.0 for those files: include its license text and keep the attribution notices. Credits are in [NOTICE](NOTICE).
- **Upstream reference engines are for comparisons only.** `tools/fetch.sh` fetches the legacy 3.3.3 wheel for the old baseline; `tools/fetch.sh --engine4` fetches the 4.x comparator pinned in [`tools/ref.lock`](tools/ref.lock). Neither is required by the C# runtime. Do not commit or ship the downloaded binaries with needle-cs.
- **Clean-room:** no code from [`cactus-compute/engine`](https://github.com/cactus-compute/engine), which has a custom non-Apache license, may be used here. Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Loading models on mobile and consoles

Files inside an Android APK (StreamingAssets) cannot be memory-mapped. Either read them into a `byte[]` and call `Model.FromBytes`, stream them with `Model.FromStream`, or copy the file once to `persistentDataPath` and call `Model.Open` on that path. iOS can map the file from the bundle path directly.

### First request in a player build

Construct one `NeedleSession` during loading rather than on first input: the first constructor builds the shared per-model vocabulary and prefills the ~140-token tool prefix, while a session restored from an `ExportPrimedPrefix` blob constructs in a few milliseconds with under a megabyte of new commit, so ship the prefix blob or create it on first run and reuse it. Call `WarmUp()` on the loading thread to run every kernel and tier path once, then ship TieredPGO enabled (or NativeAOT/ReadyToRun) so the first real request pays no JIT cost; `bench-e2e` reports session constructor milliseconds and private bytes per set for tracking this budget.

## Benchmarking

One harness covers end-to-end latency, the per-stage profile, kernels, allocations and the upstream native library. Build the CLI first (`dotnet publish src/Needle.Cli -c Release -o out/aot`).

```sh
# End to end: the two golden prompts (tools.json) plus a 10-prompt game set with 7 tools (tools/game_tools.json)
out/aot/needle bench-e2e ref/hf/needle3.cact tools/tools.json --threads 1,2,4 --reps 5

# Same run as JSON (CI artifact), with the per-stage profile of the first prompt
out/aot/needle bench-e2e ref/hf/needle3.cact tools/tools.json --threads 4 --reps 9 --profile --json > e2e.json

# Kernels: every CQ matmul shape at T=1,2,4,8,16,64 (serial and pooled), Prepare, HadamardMlp, Sinkhorn, softmax/argmax, Pool.Run barrier, TokenTrie.Allow
out/aot/needle bench ref/hf/needle3.cact --threads 4

# Upstream libneedle3.so through ctypes on the same prompts and the same prefix (never commit the wheel or the .so)
python3 tools/native_bench.py ref/hf/wheel ref/hf/needle3.cact tools/tools.json --json > native.json
```

- `bench-e2e` runs `NeedleSession` with `AutoDate = false` and an empty system prompt, so the prefix is identical to upstream `needle_init(system="")`. Tool retrieval is off. It reports prefill ms, decode us/token, TTFT, total ms and token counts as best and median over `--reps`, plus managed bytes per call (`GC.GetTotalAllocatedBytes(true)` delta, which covers worker threads) and native allocations per call.
- `--profile` drives a greedy decode (40 tokens after the prefill) on an engine instantiated with a real stage clock and prints embed, hyper (prepare, phi, mix), engram, attention (prep, QKVG, post-projection, core, gate, out, post-norm), cross, MLP, combine and logits in us/token, the `Pool.Run` count per token, and the same split for the prefill. Without `--profile` the engine uses `NoClock`, an empty struct whose calls are inlined away.
- Native allocation counts need a build with the counters compiled in: `dotnet publish src/Needle.Cli -c Release -p:NeedleAllocCounters=true -o out/aot-counters`. Otherwise the field is `null` (JSON) or `n/a` (text).
- Allocation gate: `--max-managed-bytes N` and `--max-native-allocs N` make the command exit with status 1 when the median per call exceeds the limit.
- Kernel GB/s is weight bytes per call over the best time, with the weights cycled across layers; GMAC/s counts multiply-accumulates (Kron only for `hadamard_mlp_apply`). The `Pool.Run` barrier rows need an idle machine: if workers do not get a core, the calling thread drains the empty tasks alone and the figure collapses.

### A/B method

Every performance claim compares two builds on the same machine, interleaved, best of at least 5 rounds:

```sh
python3 tools/bench_ab.py --rounds 6 \
  --a "out/base/needle bench-e2e ref/hf/needle3.cact tools/tools.json --threads 4 --reps 5 --sets golden --json" \
  --b "out/aot/needle bench-e2e ref/hf/needle3.cact tools/tools.json --threads 4 --reps 5 --sets golden --json"
```

`bench_ab.py` alternates A,B / B,A rounds, then reports the best of the per-round bests and the median of the per-round medians for both variants, with the percentage change. Expect about 15% noise on a shared machine; trust the best-of figures and repeat when A and B differ by less than the spread between rounds. `tools/native_bench.py --json` produces the same schema, so a native run can be passed as `--b` against a C# `--a` (its `threads` is `null`, which matches every thread count). The upstream C API reports tokens per second and no token counts or TTFT, so the native JSON carries `prefill_tps`, `decode_tps`, `decode_us_per_token` and a wall-clock `total_ms` around `needle_complete`; `bench-e2e` emits the same `prefill_tps` and `decode_tps` fields for a like-for-like comparison. The library spins its own worker threads and degrades badly on a loaded machine, so run it on an idle one.

### Large pages (`NEEDLE_HUGEPAGES`)

`NEEDLE_HUGEPAGES=1` is an opt-in Linux hint for weight and arena memory. When set, `Model.Open` advises `MADV_HUGEPAGE` on the mapped weights and every `Arena` of 2 MiB or more is 2 MiB-aligned and advised `MADV_HUGEPAGE`; smaller arenas keep the 64-byte alignment. Unset or `0` disables it with zero behavior change. Any other OS is a graceful no-op: Windows would need `VirtualAlloc` with `MEM_LARGE_PAGES` plus the `SeLockMemoryPrivilege` privilege, which is not implemented, and the flag is never consulted there.

Measured on a loaded Linux box (transparent hugepages `always`, so anonymous memory already collapses without the flag): `Model.Open` time is unchanged (page-cache resident either way), and two interleaved 6-round A/B runs of `bench-e2e --threads 4` disagree on decode (best-of-bests -5.7% then +0.5%, medians +2.1% then -10.4%), i.e. inside round-to-round spread and short of the 3% bar in issue #36. `perf stat -e dTLB-load-misses` swings more run-to-run than off-vs-on. Verdict: keep the flag as a harmless opt-in (it may matter on `madvise`-mode kernels), default off, no further work until a reference-box measurement shows TLB pressure. Re-run the A/B above with `--b "env NEEDLE_HUGEPAGES=1 ..."` to re-check.

## Evaluating your tool set

`needle eval` replays hand-written player commands through a real `NeedleSession` (reset between prompts) and scores the calls against expected values. Use it to choose a refusal threshold, to check that a tool set is usable, and to gate runtime policies (`MaxReasoningTokens`, `AutoDate`, `RetrievalTopK`, and later jump-forward) before turning them on.

```sh
# The shipped suite: 208 prompts over 5 game tool sets (tests/eval/*.jsonl, tools in tests/eval/tools/*.json)
out/aot/needle eval ref/hf/needle3.cact tests/eval --policy AutoDate=false RetrievalTopK=64

# Your own tool set: one JSON line per prompt, tools in <dir>/tools/<id>.json
out/aot/needle eval ref/hf/needle3.cact mygame/eval --json > eval.json

# Side by side: --baseline settings versus --policy settings, with the per-prompt regressions and improvements
out/aot/needle eval ref/hf/needle3.cact tests/eval --baseline AutoDate=false --policy AutoDate=false MaxReasoningTokens=32 --max-drop 0.02
```

Dataset line: `{"tools":"rts","query":"move to 120, 45","expected":[{"name":"move_to","args":{"x":120,"y":45}}],"tags":["ci"]}`. An empty `expected` means the prompt is out of domain and must produce no call. Calls are compared in order, and unexpected extra arguments fail the call. Argument matchers: a bare value is an exact match, `{"near":100,"tol":2}` a number within a tolerance, `{"contains":"orc"}` a case-insensitive substring, `{"oneOf":["line","wedge"]}` an enum choice, `{"any":true}` any present value. Options: `--tag ci` selects the 20-prompt subset that `EvalTests` runs, `--limit N` takes a round-robin sample over tool sets, `--json` writes every case, `--verbose` lists all misses, `--min-accuracy f` and `--max-drop f` set the exit status. New runtime policies register as one `PolicySetting` line in `src/Needle.Cli/EvalPolicies.cs`.

How to read the report:

- **exact** is the fraction of in-domain prompts whose complete call list was right and was not refused. **tool** and **args** score the model output before refusal, so they show routing and extraction quality on their own. **no-call** is the fraction of out-of-domain prompts that produced no executed call.
- **calibration** groups every reply that carries a call by its confidence. A usable threshold sits where accuracy in the bin clearly beats the bins below it. The model is monotone but not sharp: in the reference run, calls under 0.1 are right 7% of the time and calls above 0.5 are right 86% to 100% of the time.
- **RefuseBelow curve** re-scores the same replies at each threshold. *Coverage* is the share of in-domain prompts that still execute, *precision* the share of executed calls that are exactly right, *false-call* the share of out-of-domain prompts that still execute a call, and *wrong executed* the count of executed calls that are wrong. Pick the row whose wrong-executed count your game can tolerate.

Reference run (needle3, 4 threads, `AutoDate=false RetrievalTopK=64`, greedy, 208 prompts): exact 65.9%, tool 77.2%, args 72.7%, no-call 78.1%, median 200 ms per prompt. By set: chains 73.5%, dialogue 60.6%, rpg 47.2%, rts 63.9%, settings 83.8%. The default threshold 0.1 gives the best overall accuracy (67.8%) but still executes 40 wrong calls; 0.3 executes 22 (precision 82%, coverage 68%) and 0.5 executes 7 (precision 92%, coverage 47%). For commands where a wrong action is worse than a repeated prompt, start at `RefuseBelow = 0.3` and raise it for destructive commands. The Unity samples use 0.3; the engine default stays upstream's 0.1.

### Tool design tips

These come from the misses in the suite above; re-measure on your own tools.

- **Leave tool retrieval off unless the catalog is too big for the context.** Retrieval is off by default, as in upstream Needle 3, which has no retrieval head and reads the whole tool set. Setting `RetrievalTopK` below your tool count makes the session embed the query and re-prime a `RetrievalTopK`-tool prefix per prompt. At `RetrievalTopK = 5` on the 8-tool sets this lost 6.8 points of exact accuracy (65.9% to 59.1%) and tripled median latency (about 160 ms to 520 ms). For large catalogs, prefer splitting tools by game state.
- **Name tools with the verb the player says.** `set_formation` for "switch to wedge" worked, but "heal Lyra" became `recruit_member(Lyra)` at confidence 0.75 and "revive Elric" became `equip_item`, because spells hid behind the generic `cast_spell(spell=...)`. Prefer one tool per spoken verb (`heal`, `revive`), and avoid several tools that all read as "do something to a party member" (`give_item`, `use_item`, `equip_item`).
- **Use enums for closed vocabularies and booleans or integers for toggles.** The settings set (enums, booleans, slots) scored 83.8% exact, the rpg set with free-text item and member names 47.2%. Free-text arguments are where the model copies the wrong word (`give_item(to="arrow")`).
- **Do not require arguments the player will not say.** "light a torch" has no target, and the model invents one. Default the argument in game code or give the tool a separate no-target variant.
- **Expect long chains to drift.** Two-call sentences are mostly right, but "move to 1 1, then 2 2, then 3 3" came back as (1,2),(2,3) and "go to 10 10, then 20 20" as a single `move_to(10,20)`. Split three-command sentences in the UI or execute and re-prompt.
- **A catch-all tool attracts out-of-domain prompts.** With a `say(text)` tool in the chains set, "tell me a joke" became `say("joke")`; in the settings set the same prompt became `toggle_subtitles(true)`. Out-of-domain prompts executed a call 22% of the time at threshold 0.1 and 0% at 0.5 and above, so a higher threshold is the fix, not tool descriptions.
- **Do not cap or skip reasoning.** `MaxReasoningTokens=32` cost 8.5 points and `0` cost 31 points of exact accuracy.
- **Pin `AutoDate=false` for tests.** The date and time change the prompt, and 14 prompts flipped between right and wrong (8 lost, 6 gained, no net change) when it was on. Leave it on only if your tools need the date.

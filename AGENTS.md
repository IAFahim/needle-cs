# needle-cs: start here

## Start here (mandatory)

1. Pull and read the field notes before any work: `git -C <clone of IAFahim/unity-cli-skill> pull --ff-only`, then `skills/unity-cli-field-notes/SKILL.md` top to bottom. Owner rules 1-23 apply here: decide instead of asking (15), own issue lifecycle (17), know the project before touching it (18), search the web when stuck (20), push what you learned back (1).
2. Hard rules for this repo: newest Unity 7 editor only; one Unity process at a time (`mkdir _work/unity.lock`); never hand-edit Unity-serialized files; no code comments; zero warnings from our own code; a failing or skipped gate is never ticked as done; keep one flat folder per assembly at `unity/com.needle.inference/` root named identically to its `.asmdef` `"name"`, with `UNITY_INCLUDE_TESTS` on test assemblies and `versionDefines`+`defineConstraints` on optional bridges.
3. Then read `README.md` and `docs/API_AND_ARCHITECTURE.md`. The roadmap is `plan.md`; open work is in GitHub issues.

## What it is

A zero-allocation, unsafe C# inference engine for two on-device models from Cactus Compute: Needle 3 (schema-constrained tool calling, extraction, retrieval, embeddings) and Whistle (speech to text). It reads `.cact` model files in place and runs them on AVX2/AVX-VNNI, ARM64 NEON or a scalar fallback, picked per CPU at runtime. It targets .NET 10 (JIT and NativeAOT), `netstandard2.1`, and Unity 7 through the `com.needle.inference` package.

## Who uses it, how

- Game developers: a game thread submits a player's free-form order to `NeedleHost` and polls a typed command back, with 0 B allocated per poll (`samples/SquadCommander`, the Unity samples).
- .NET apps and tools: `NeedleSession` for tool calls, `Whistle` for transcripts, `VoiceSession`/`VoiceHost` for voice straight to a tool call; the `needle` CLI for `call`, `run`, `voice`, `eval` and the benches.

## Shape of the data

| Layer | Input | Output | Where |
|---|---|---|---|
| Model | `.cact` file or bytes | mapped weights and codebooks | `Model.cs`, `ModelMemory.cs` |
| Engine | token ids | logits, KV cache rows | `Engine.cs`, `Blocks.cs`, `Pool.cs` |
| Grammar | tool JSON schemas | `GrammarProgram` tables, per-byte accept, token masks | `Grammar.cs`, `TokenTrie.cs` |
| Session | UTF-8 query | `Reply` plus call JSON or typed commands | `NeedleSession.cs`, `CallReplay.cs` |
| Host | channel requests | channel replies, one dedicated thread | `Hosting/` |
| Whistle | 16 kHz PCM | transcript, word times | `Whistle*.cs`, `Voice.cs` |

Tool schema contract: `parameters` is one object schema with `properties`; `anyOf` and `oneOf` inside it are unions (see `docs/API_AND_ARCHITECTURE.md`).

## How to verify

- `tools/fetch.sh` (pinned model and audio files, checked against `tools/ref.lock`), then `dotnet test tests/Needle.Tests -c Release`.
- After changing anything under `src/Needle` or `src/Needle.Generators`: `tools/pack-unity.sh`, commit the source mirror and any changed generator analyzer with Unity-imported metadata, and check with `tools/pack-unity.sh --check`.
- Unity: `tools/unity-ci.sh lint|fresh-install|editmode|playmode` (the self-hosted runner runs the same steps).
- Benches: `out/aot/needle bench-e2e ref/hf/needle3.cact tools/tools.json --threads 1,4 --reps 5 --json`, compared with `tools/bench_ab.py` on an idle machine.

# Tokenizer performance and parity

This is a tokenizer-only benchmark. It never runs inference or calls tools. Default: a deterministic 2,053-piece synthetic vocabulary. Pass the path of a local, verified Needle3 `.cact` file to exercise the production vocabulary instead. The same harness builds against the unmodified `0205ee0` baseline.

```sh
dotnet build benchmarks/Tokenizer/Tokenizer.csproj -c Release -p:NeedleAllocCounters=true
dll=benchmarks/Tokenizer/bin/Release/net10.0/Needle.Tests.dll
dotnet "$dll" parity
dotnet "$dll" parity ref/hf/needle3.cact
dotnet "$dll" bench ref/hf/needle3.cact
```

For an independent A/B run, copy this benchmark directory without its bin/obj folders into a clean baseline checkout, build each in Release, and alternate the two runs on one idle CPU. The parity mode streams the complete length-prefixed token IDs from 12,014 deterministic inputs per vocabulary (random bytes, ties, marker prefixes, truncated UTF-8, and 64-KiB capacity boundaries). It also checks that shared and standalone tokenizers agree.

## Measured result

Linux x86-64, .NET SDK 10.0.401, repository-pinned Needle3 SHA-256 `c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38`. Seven alternating samples on a shared host: medians describe these inputs; wall timings vary. See [raw samples](results/linux-x64-needle3.csv). The relative reduction in requested constructor memory does not measure peak RSS or overall model memory.

| Actual model, 8,192-piece vocabulary | Baseline | Candidate |
| --- | ---: | ---: |
| Standalone constructor native bytes (tables + 64 KiB input capacity) | 21,495,808 | 5,158,728 |
| Per shared-vocabulary tokenizer constructor native bytes (scratch, same capacity) | 11,997,672 | 4,915,440 |
| Six short commands, µs/encode | 4.07 | 3.03 |
| Repeated 2,048-byte letter / space, µs/encode | 49.08 | 37.31 |
| Repeated 1,024-byte literal, µs/encode | 21.31 | 11.54 |

Both versions allocated **zero** native and managed bytes during all timed warm loops. Production-vocabulary ID-stream digest, both revisions: `FD30A148FA17E91E16D1E574263BA56DAC7FAF4BEA543B5ECFA9D720B84442E1`. Synthetic-vocabulary digest, both: `209F00BF8F48B0446CA06CFE50AE5780F100872790666CB02FC4D2091A212A23`. This benchmark does not establish an end-to-end voice-model speedup.

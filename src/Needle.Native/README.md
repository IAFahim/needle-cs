# Text C ABI prototype

`needle_cs` exports the four Needle 3.x text entry points used by `tools/native_bench.py` and two project-specific extensions. It is a separate NativeAOT library; do not rename it over the vendor library. Nothing here changes the managed runtime or its netstandard2.1 fallback.

Pass the bytes of a trusted Needle 3 text model to `needle_load`. The library copies them before returning; the caller can free them immediately. A successful reload discards the previous session. Pass a NUL-terminated UTF-8 system string (or NULL), a tool-schema string and NULL to `needle_init`; the return value is the primed prefix token count. There is one process-wide session. Entry points are serialized, but a sequence of calls is not atomic: do not interleave independent conversations.

`needle_complete` takes a UTF-8 query, NULL audio, zero samples, a positive token budget, and caller-owned output including room for the final NUL. A successful call returns the JSON byte length without the NUL. Non-success is negative; model-reported failures may still contain a JSON error. Overlong output is never truncated: the output is emptied and the session resets rather than replaying an invisible committed turn. History is preserved across successful completions. If reset cannot rewind, the library drops the session and model; load and initialize again. A different token budget can be selected after init or reset, not mid-conversation. The call budget uses managed limits for reasoning and calls; a result over the requested total is rejected, not returned as a successful truncated response.

`needle_cs_greedy` accepts token IDs, runs an independent raw decoder for exactly the requested number of steps and writes generated token IDs. It does not modify the conversational session, apply tool grammar, or stop on an end token. Valid, non-overlapping caller buffers of the declared lengths are required. `needle_cs_unload` releases the model and session; repeated unloads are harmless.

## Verify

For Linux x64, from repository root with .NET 10, a C11 compiler, Python 3 and the model from `tools/ref.lock`:

```sh
dotnet publish src/Needle.Native -c Release -r linux-x64 -warnaserror -o out/abi
dotnet build tests/Needle.Native.Smoke/ManagedOracle.csproj -c Release -warnaserror
export NEEDLE_TIER=scalar DOTNET_EnableHWIntrinsic=0
cc -std=c11 -Wall -Wextra -Werror tests/Needle.Native.Smoke/smoke.c "$PWD/out/abi/needle_cs.so" "-Wl,-rpath,$PWD/out/abi" -o out/abi/smoke
out/abi/smoke ref/hf/needle3.cact tools/tools.json > out/abi/native.jsonl
dotnet tests/Needle.Native.Smoke/bin/Release/net10.0/ManagedOracle.dll ref/hf/needle3.cact tools/tools.json > out/abi/managed.jsonl
python3 tests/Needle.Native.Smoke/check.py out/abi/managed.jsonl out/abi/native.jsonl
python3 tools/native_bench.py out/abi/needle_cs.so ref/hf/needle3.cact tools/tools.json --sets all --reps 1 --warmup 0
```

The C smoke compares eight generated IDs, two different tool requests and a reset replay against a separate managed process. It checks function arguments, reasoning, response, prefix/decode counts and failure controls; it does not compare clocks. The hosted matrix runs this strict comparison twice on each platform: with the portable binary and the same scalar policy in both processes, and with a separate binary published using `-p:IlcInstructionSet=native` and automatic dispatch in both processes. The host build is for comparison on that runner, not distribution. The Windows run of the original, unmatched comparison returned the same eight IDs and tool calls, but a different reasoning sequence for one request. A portable NativeAOT publish need not enable the same instructions as the managed JIT. The checker still rejects any reasoning or token-count difference under the matched policies; an unrun job is not a passing platform.

This is not every symbol, option or output of the vendor ABI. Audio input, transcribe, embed, per-thread tuning and generic typed tool-command buffers are not provided. The greedy token buffer is not a typed tool-command buffer. The convenience JSON path allocates, and this is neither a throughput benchmark nor an on-device/Unity/Burst claim. The repository W02 ctypes declarations and existing managed implementations are the source for this adapter. No vendor implementation, binary, model or downloaded fixture belongs in the patch.

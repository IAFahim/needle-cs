# Text C ABI prototype

`needle_cs` exports the four Needle 3.x text entry points used by `tools/native_bench.py` and three project-specific extensions. It is a separate NativeAOT library; do not rename it over the vendor library. Nothing here changes the managed runtime or its netstandard2.1 fallback.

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

This is not every symbol, option or output of the vendor ABI. Audio input, transcribe, embed, per-thread tuning and typed per-argument values are not provided. The greedy token buffer is not a typed tool-command buffer. The convenience JSON path allocates, and this is neither a throughput benchmark nor an on-device/Unity/Burst claim. The repository W02 ctypes declarations and existing managed implementations are the source for this adapter. No vendor implementation, binary, model or downloaded fixture belongs in the patch.
### Versioned text result call descriptors

`needle_cs_complete_calls_v1` completes the same text-only turn as `needle_complete`, writes the existing UTF-8 JSON to `output`, and additionally projects each accepted tool call into a 16-byte `needle_cs_call_v1` record and a shared byte arena. The four unsigned 32-bit fields are native-endian byte offsets and lengths into that arena, not pointers or C strings. Function names are UTF-8 and arguments are still UTF-8 JSON; **not** typed argument values or a vendor ABI.

Return the JSON byte count excluding NUL on success; a response with no calls has zero output record and arena counts. Zero-capacity caller buffers can be NULL. Nonzero declared capacities require valid, writable, correctly aligned, non-overlapping storage. `calls_written` and `arena_written` are required. If the JSON, record or arena cannot fit the completed turn, or it exceeds the decode budget, the call returns negative, zeroes both counts and empties the JSON without writing either record or arena. **This rewinds the whole conversation to the primed prefix**, just like the existing text ABI. This is not a sizing call: it does not return required capacities or preserve the result for a retry. A caller that needs prior turns must reconstruct them before retrying. If reset itself fails, load the model and initialize again.

Null-required pointers, negative capacities and an inadmissible or mid-conversation budget change are rejected without decoding. A model-reported error can return negative with JSON containing the error (if it fits), but no records; that differs from a capacity failure or caught exception. Ignore record or arena contents on any negative return. All supplied storage belongs to the caller and can be read after the call returns.

This is an additive Needle-CS export only. It does not change the vendor header, complete W11's typed argument contract, or provide audio/Unity/iOS/console support.

To verify the typed sidecar after the legacy check, link
`tests/Needle.Native.Smoke/typed-smoke.c` against the same native library, run it
with the same model, tools and dispatch policy to produce `out/abi/typed.txt`, then:

```sh
python3 tests/Needle.Native.Smoke/typed-check.py out/abi/native.jsonl out/abi/typed.txt
```

The ordinary matrix still runs the legacy C/managed comparison first. The new
probe separately checks layout, UTF-8 byte boundaries, buffer rejection/rewind,
invalid pointers, and a no-call text response. Each job checks its own legacy
call counts, and portable Linux additionally requires real multiple-record coverage.

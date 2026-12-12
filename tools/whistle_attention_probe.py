import os
from pathlib import Path
import statistics
import subprocess
import tarfile
import tempfile

from whistle_vnni_ab import BASELINE, CLIP, MODEL, THREADS, replace_once


REFERENCE = "429da318f1db45ab947e2be625737d091ddda3e4"
ROOT = Path(__file__).resolve().parent
PATCH = ROOT / "whistle_four_head_wide.patch"
PROBE = ROOT / "WhistleAttentionProbe.cs"
MODES = ("reference", "int8-values", "approximate-sigmoid", "four-head-wide")
METRICS = ("attention", "encoder MLP", "attention gate", "total", "values", "value accumulation")


def extract_revision(target, archive):
    subprocess.run(["git", "archive", "--output", archive, REFERENCE], check=True)
    with tarfile.open(archive) as files:
        files.extractall(target, filter="data")


def baseline_file(path):
    return subprocess.check_output(["git", "show", f"{BASELINE}:{path}"])


def prepare_variant(source, variant):
    blocks = source / "src/Needle/Blocks.cs"
    if variant == "int8-values":
        blocks.write_bytes(baseline_file("src/Needle/Blocks.cs"))
        replace_once(blocks, "Ops.FastSigmoid(v)", "Ops.Sigmoid(v)")
    elif variant == "approximate-sigmoid":
        (source / "src/Needle/Ops.cs").write_bytes(baseline_file("src/Needle/Ops.cs"))
        replace_once(blocks, "Ops.Sigmoid(v)", "Ops.FastSigmoid(v)")
    elif variant == "four-head-wide":
        patch = PATCH.read_text(encoding="utf-8").encode("utf-8")
        subprocess.run(["git", "apply", "-"], input=patch, cwd=source, check=True)


def instrument(source, variant):
    encoder = source / "src/Needle/Whistle.cs"
    replace_once(encoder, "    void RunSelfAttention(", """    internal long BenchmarkAttentionTicks { get; set; }
    internal long BenchmarkMlpTicks { get; set; }
    internal long BenchmarkGateTicks { get; set; }
    internal bool BenchmarkProfileAttention { get; set; }
    internal int BenchmarkHeadsPerGroup => g.Heads / g.KvHeads;
    internal System.Collections.Generic.List<int> BenchmarkTokens { get; set; } = new();

    void RunSelfAttention(""")
    for call, counter in (
        ("MlpBatch.Run(pool, &batch, count);", "BenchmarkMlpTicks"),
        ("RunFrames(&ExecuteAttnGatePrepare, ref job, count);", "BenchmarkGateTicks"),
    ):
        replace_once(encoder, f"        {call}", f"""        {{
            var stageStart = System.Diagnostics.Stopwatch.GetTimestamp();
            {call}
            {counter} += System.Diagnostics.Stopwatch.GetTimestamp() - stageStart;
        }}""")
    replace_once(encoder, "        AttentionBatch.Run(pool, &attention, count);", """        Attention.BenchmarkProfileValues = BenchmarkProfileAttention;
        var attentionStart = System.Diagnostics.Stopwatch.GetTimestamp();
        AttentionBatch.Run(pool, &attention, count);
        BenchmarkAttentionTicks += System.Diagnostics.Stopwatch.GetTimestamp() - attentionStart;
        Attention.BenchmarkProfileValues = false;""")
    replace_once(source / "src/Needle/Whistle.Decode.cs", "        BuildText(pass, align);", """        BenchmarkTokens = pass.Tokens;
        BuildText(pass, align);""")

    blocks = source / "src/Needle/Blocks.cs"
    replace_once(blocks, "    [SkipLocalsInit]\n    public static void GroupVnni(", """    internal static bool BenchmarkProfileValues { get; set; }
    internal static long BenchmarkValueTicks, BenchmarkAccumulationTicks;
    internal static int BenchmarkValueCalls;

    [SkipLocalsInit]
    public static void GroupVnni(""")
    code = blocks.read_text(encoding="utf-8")
    kernel = "ValuesInt8" if variant == "int8-values" else "ValuesFloat"
    group_start = code.index("    public static void GroupVnni(")
    call = f"        {kernel}(tile, inverse);"
    call_start = code.index(call, group_start)
    clock = "System.Diagnostics.Stopwatch.GetTimestamp()"
    instrumented = f"""        var valueStart = BenchmarkProfileValues ? {clock} : 0;
{call}
        if (valueStart != 0)
        {{
            BenchmarkValueTicks += {clock} - valueStart;
            BenchmarkValueCalls++;
        }}"""
    code = code[:call_start] + instrumented + code[call_start + len(call):]
    value_start = code.index(f"    public static void {kernel}(")
    accumulation = code.index("        for (var firstHead = 0;", value_start)
    end = code.index("\n    }", accumulation)
    code = (code[:accumulation] + f"        var accumulationStart = BenchmarkProfileValues ? {clock} : 0;\n"
            + code[accumulation:end] + f"\n        if (accumulationStart != 0) BenchmarkAccumulationTicks += {clock} - accumulationStart;"
            + code[end:])
    blocks.write_text(code, encoding="utf-8")
    if variant == "four-head-wide":
        replace_once(blocks, "            AccumulateFloatWide<FourHeads>(tile, inverse);", f"""            var wideStart = BenchmarkProfileValues ? {clock} : 0;
            AccumulateFloatWide<FourHeads>(tile, inverse);
            if (wideStart != 0) BenchmarkAccumulationTicks += {clock} - wideStart;""")
    (source / "src/Needle.Cli/Program.cs").write_bytes(PROBE.read_bytes())


def invoke(binary, mode):
    return subprocess.check_output([binary, MODEL, CLIP, str(THREADS), mode], text=True).rstrip("\r\n").split("\t")


def verify(binaries):
    reference = None
    for variant, binary in binaries.items():
        count, tiles, stages, tokens, transcript = invoke(binary, "verify")
        print(f"{variant} {count} tiles SHA256 {tiles}, encoder and decoder stage SHA256 {stages}, tokens {tokens}, text {transcript}", flush=True)
        fingerprint = (count, tiles, stages, tokens, transcript)
        if variant == "reference":
            reference = fingerprint
        elif variant == "four-head-wide" and fingerprint != reference:
            raise ValueError("Candidate differs from the 429da31 tile or Whistle byte output")


def compare(binaries, mode, rounds):
    measurements = {key: [] for key in binaries}
    geometry = None
    for round_index in range(rounds):
        offset = round_index % len(MODES)
        order = MODES[offset:] + MODES[:offset]
        for variant in order:
            result = invoke(binaries[variant], mode)
            metrics = tuple(float(value) for value in result[:len(METRICS)])
            calls, frames, tokens = result[len(METRICS):]
            workload = (calls, frames, len(tokens.split(",")))
            if geometry is None:
                geometry = workload
                print(f"{mode}: {CLIP.name}, {frames} encoder frames, {workload[2]} decoder tokens, "
                      f"{THREADS} thread, {calls} timed tiles per clip", flush=True)
            if workload != geometry or (mode == "profile" and int(calls) == 0):
                raise ValueError(f"Unequal workload for {variant}: {workload}")
            measurements[variant].append(metrics)
            timings = ", ".join(f"{label} {value:.3f}" for label, value in zip(METRICS, metrics))
            print(f"{mode} round {round_index + 1} {variant} ms: {timings}", flush=True)
    for variant, samples in measurements.items():
        for index, label in enumerate(METRICS):
            values = [sample[index] for sample in samples]
            if not any(values):
                continue
            paired = [sample[index] - reference[index] for sample, reference in zip(samples, measurements["reference"])]
            print(f"{mode} {variant} {label} ms: best {min(values):.3f}, median {statistics.median(values):.3f}, "
                  f"paired median delta {statistics.median(paired):+.3f}", flush=True)


def compare_activation(binaries):
    modes = ("reference", "approximate-sigmoid")
    samples = {mode: [] for mode in modes}
    for round_index in range(12):
        for variant in modes if round_index % 2 == 0 else reversed(modes):
            ns, width, digest = invoke(binaries[variant], "activation")
            samples[variant].append(float(ns))
            print(f"activation round {round_index + 1} {variant}: {ns} ns per {width}-value row, SHA256 {digest}", flush=True)
    for variant, timings in samples.items():
        print(f"activation {variant} ns per row: best {min(timings):.3f}, median {statistics.median(timings):.3f}", flush=True)


def main():
    scratch_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(f"master {BASELINE}\nreference {REFERENCE}\nscratch head {scratch_head}", flush=True)
    with tempfile.TemporaryDirectory(prefix="needle-whistle-attention-") as scratch:
        archive = Path(scratch) / "reference.tar"
        binaries = {}
        for variant in MODES:
            source = Path(scratch) / variant
            extract_revision(source, archive)
            prepare_variant(source, variant)
            instrument(source, variant)
            subprocess.run(["dotnet", "publish", "src/Needle.Cli", "-c", "Release", "-o", "out/ab"], cwd=source, check=True)
            binaries[variant] = source / "out/ab" / ("needle.exe" if os.name == "nt" else "needle")
        verify(binaries)
        compare(binaries, "timing", 12)
        compare(binaries, "profile", 12)
        compare_activation(binaries)


if __name__ == "__main__":
    main()

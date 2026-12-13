import os
from pathlib import Path
import statistics
import subprocess
import tarfile
import tempfile


BASELINE = "a5c0ca07075003ce16764113e731b8d3e701c875"
THREADS = 1
ROUNDS = 6
MODEL = Path("ref/hf/whistle/whistle.cact").resolve()
CLIP = Path("ref/audio/record.wav").resolve()

PROBE = """using System;
using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using Needle;

using var model = Model.Open(args[0]);
var pcm = Wav.Read(args[1]);
using var whistle = new Whistle(model, int.Parse(args[2])) { BeamWidth = 1 };
unsafe
{
    if (!AvxVnni.IsSupported || !Attention.CanSplitPositions || (void*)Kernels.Active.AttentionTile != null ||
        Environment.GetEnvironmentVariable("NEEDLE_NOVNNI") != null || whistle.BenchmarkHeadsPerGroup <= 1)
        throw new InvalidOperationException("The clip must exercise AVX-VNNI grouped attention.");
}

whistle.Transcribe(pcm, language: "en");
whistle.BenchmarkAttentionTicks = 0;
var start = Stopwatch.GetTimestamp();
var transcript = whistle.Transcribe(pcm, language: "en");
var totalMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
var attentionMs = whistle.BenchmarkAttentionTicks * 1000.0 / Stopwatch.Frequency;
if (attentionMs <= 0 || whistle.BenchmarkTokens.Count == 0)
    throw new InvalidOperationException("Expected encoder attention and decoded tokens.");
Console.WriteLine($"{attentionMs:F6}\\t{totalMs:F6}\\t{whistle.Frames}\\t{whistle.BenchmarkTokens.Count}\\t{string.Join(',', whistle.BenchmarkTokens)}\\t{transcript.Text.ReplaceLineEndings(" ")}");
"""


def replace_once(path, old, new):
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise ValueError(f"Expected one instrumentation point in {path}: {old}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def publish_probe(worktree):
    encoder = worktree / "src/Needle/Whistle.cs"
    replace_once(encoder, "    void RunSelfAttention(", """    internal long BenchmarkAttentionTicks { get; set; }
    internal int BenchmarkHeadsPerGroup => g.Heads / g.KvHeads;
    internal System.Collections.Generic.List<int> BenchmarkTokens { get; set; } = new();

    void RunSelfAttention(""")
    replace_once(encoder, "        AttentionBatch.Run(pool, &attention, count);", """        var attentionStart = System.Diagnostics.Stopwatch.GetTimestamp();
        AttentionBatch.Run(pool, &attention, count);
        BenchmarkAttentionTicks += System.Diagnostics.Stopwatch.GetTimestamp() - attentionStart;""")
    replace_once(worktree / "src/Needle/Whistle.Decode.cs", "        BuildText(pass, align);", """        BenchmarkTokens = pass.Tokens;
        BuildText(pass, align);""")
    (worktree / "src/Needle.Cli/Program.cs").write_text(PROBE, encoding="utf-8")
    subprocess.run(["dotnet", "publish", "src/Needle.Cli", "-c", "Release", "-o", "out/ab"], cwd=worktree, check=True)
    return worktree / "out/ab" / ("needle.exe" if os.name == "nt" else "needle")


def compare(binaries):
    workload = None
    samples = {name: [] for name in binaries}
    for round_index in range(ROUNDS):
        order = list(binaries) if round_index % 2 == 0 else list(reversed(binaries))
        for name in order:
            result = subprocess.check_output([binaries[name], MODEL, CLIP, str(THREADS)], text=True)
            attention_ms, total_ms, frames, tokens, token_ids, transcript = result.rstrip("\r\n").split("\t", 5)
            current = (frames, tokens, token_ids, transcript)
            if workload is None:
                workload = current
                print(f"{CLIP.name}, {frames} encoder frames, {tokens} decoder tokens, {THREADS} thread, greedy English", flush=True)
                print(f"Tokens {token_ids}\nTranscript {transcript}", flush=True)
            if current != workload:
                raise ValueError(f"{name} changed encoder frames, decoded token IDs or transcript: {current}")
            samples[name].append((float(attention_ms), float(total_ms)))
            print(f"Round {round_index + 1} {name} encoder attention {attention_ms} ms, total {total_ms} ms", flush=True)

    for name, measures in samples.items():
        attention, total = zip(*measures)
        print(f"{name} encoder attention best {min(attention):.3f} ms, median {statistics.median(attention):.3f} ms. "
              f"Total best {min(total):.3f} ms, median {statistics.median(total):.3f} ms.", flush=True)


def main():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    revisions = {"baseline": BASELINE, "head": head}
    print(f"baseline {BASELINE}\nhead {head}", flush=True)
    with tempfile.TemporaryDirectory(prefix="needle-whistle-ab-") as scratch:
        binaries = {}
        archive = Path(scratch) / "source.tar"
        for name, revision in revisions.items():
            source = Path(scratch) / name
            subprocess.run(["git", "archive", "--output", archive, revision], check=True)
            with tarfile.open(archive) as files:
                files.extractall(source, filter="data")
            binaries[name] = publish_probe(source)
        compare(binaries)


if __name__ == "__main__":
    main()

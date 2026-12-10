import argparse
import json
from pathlib import Path
import re
import sys

TARGET = "Needle.Tests.TriggerTests.WarmNetstandardTriggerAllocatesNothing"
ASSERT = "Needle.Tests.TriggerTests.AssertWarmMatchAllocatesNothing"
RUNTIME = "10.0.16"
SIZES = {"shared": 879, "isolated": 1}
PATH = r"[^\r\n]*[/\\]TriggerTests\.cs"
ROWS = re.compile(r"(?m)^  (Passed|Failed|Skipped) (.+?) \[[^\]\n]+\][ \t]*$")
MARKER = re.compile(r"(?m)^trigger-allocation bytes=([1-9][0-9]*) target=netstandard2\.1 route=nfa "
                    r"runtime=10\.0\.16 threadPool=(True|False) syncContext=(True|False)[ \t]*$")
WITNESS = "target_zero_assertion_failed"


def classify(raw, status, total, line, caller):
    log = re.sub(r"(?m)^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z ", "", raw)
    runtime = re.findall(r"VSTest Adapter[^\n]*\(64-bit \.NET ([0-9.]+)\)", log)
    counts = {}
    for key in ("Total tests", "Passed", "Failed", "Skipped"):
        rows = re.findall(rf"(?m)^\s*{key}:[ \t]*(\d+)[ \t]*$", log)
        counts[key] = int(rows[0]) if len(rows) == 1 else (None if rows else 0)
    result = {"exit": status, "runtime_versions": runtime, "counts": counts,
              "verdict": "unverified", "bytes": None}
    rows = list(ROWS.finditer(log))
    named = [(i, row) for i, row in enumerate(rows) if row[2] == TARGET]
    if (runtime != [RUNTIME] or counts["Total tests"] != total or counts["Skipped"] != 0 or
            len(named) != 1):
        return result
    i, row = named[0]
    block = log[row.end():rows[i + 1].start() if i + 1 < len(rows) else len(log)]
    markers = MARKER.findall(log)
    if status == 0 and row[1] == "Passed" and counts["Passed"] == total and counts["Failed"] == 0:
        if "trigger-allocation bytes=" not in log:
            result["verdict"] = "passed"
        return result
    if status != 1 or row[1] != "Failed" or counts["Passed"] != total - 1 or counts["Failed"] != 1:
        return result
    observed = re.findall(r"(?m)^\s*Actual:[ \t]*([1-9][0-9]{0,18})[ \t]*$", block)
    expected = re.findall(r"(?m)^\s*Expected:[ \t]*(\d+)[ \t]*$", block)
    spot = lambda method, at: re.findall(
        rf"(?m)^\s+at {re.escape(method)}\([^\n]* in {PATH}:line {at}[ \t]*$", block)
    if (len(observed) == 1 and expected == ["0"] and len(markers) == 1 and
            log.count("trigger-allocation bytes=") == 1 and markers[0][0] == observed[0] and
            len(spot(ASSERT, line)) == len(spot(TARGET, caller)) == 1):
        result.update(verdict=WITNESS, bytes=int(observed[0]), route="nfa", target_framework="netstandard2.1",
                      thread_pool=markers[0][1] == "True", synchronization_context=markers[0][2] == "True")
    return result


def self_test():
    runner = "xUnit.net VSTest Adapter v3 (64-bit .NET 10.0.16)\n"
    failure = (
        runner + "trigger-allocation bytes=2104 target=netstandard2.1 route=nfa runtime=10.0.16 threadPool=True syncContext=True\n"
        f"  Failed {TARGET} [81 ms]\n"
        "   Expected: 0\n   Actual: 2104\n"
        f"   at {ASSERT}(MatchTrigger match) in /tmp/TriggerTests.cs:line 70\n"
        f"   at {TARGET}() in /tmp/TriggerTests.cs:line 44\n"
        "Total tests: 879\nPassed: 878\nFailed: 1\n"
    )
    assert classify(failure, 1, 879, 70, 44)["bytes"] == 2104
    assert classify(failure.replace("879", "1").replace("878", "0"), 1, 1, 70, 44)["bytes"] == 2104
    for total in (1, 879):
        passed = runner + f"  Passed {TARGET} [81 ms]\nTotal tests: {total}\nPassed: {total}\n"
        assert classify(passed, 0, total, 70, 44)["verdict"] == "passed"
    for a, b in [
        ("WarmNetstandardTriggerAllocatesNothing", "WarmNet10TriggerAllocatesNothing"),
        ("line 70", "line 71"), ("line 44", "line 45"), ("Expected: 0", "Expected: 1"),
        ("Actual: 2104", "Actual: 2105"), ("route=nfa", "route=fallback"),
        ("target=netstandard2.1", "target=net10.0"), ("Failed: 1", "Failed: 2"),
        ("VSTest Adapter v3", "unknown host"), ("Skipped:", "Skipped: 1"),
    ]:
        altered = failure.replace(a, b) if a in failure else failure + b + "\n"
        assert classify(altered, 1, 879, 70, 44)["verdict"] == "unverified", (a,b)
    no_marker = "\n".join(line for line in failure.splitlines() if "trigger-allocation bytes=" not in line)
    assert classify(no_marker, 1, 879, 70, 44)["verdict"] == "unverified"
    assert classify(failure, 2, 879, 70, 44)["verdict"] == "unverified"
    assert classify(failure, 0, 879, 70, 44)["verdict"] == "unverified"
    print("Planted 2104-byte detector and negative test, stack, route, metadata, count and exit controls passed.")


def read_pair(out, line, caller, identity):
    rows = [x.split() for x in (out / "exits.txt").read_text().splitlines()]
    if [x[0] for x in rows] != list(SIZES) or any(len(x) != 2 for x in rows):
        raise ValueError("Expected exactly one full shard followed by one exact isolated test")
    trials = {}
    for lane, status in rows:
        log = (out / f"{lane}.log").read_text(encoding="utf-8", errors="replace")
        trials[lane] = classify(log, int(status), SIZES[lane], line, caller)
    pair = [trials[x]["verdict"] for x in SIZES]
    if identity or "unverified" in pair:
        result = "Blocked: source/binary integrity or strict log signatures did not verify"
    else:
        result = {
            ("passed", "passed"): "Inconclusive: neither unchanged sample reproduced; not a repair",
            (WITNESS, "passed"): "Observed only in the integrated shard in this pair; origin not established",
            ("passed", WITNESS): "Observed in the isolated process in this pair; origin not established",
            (WITNESS, WITNESS): "Reproduced in both unchanged contexts; origin not established",
        }[tuple(pair)]
    receipt = {"pair": trials, "source_and_binaries_unchanged": not identity,
               "assert_line": line, "caller_line": caller, "verdict": result}
    (out / "pair.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    # Reruns serve diagnosis only. Preserve actual failing exit even if classified.
    return next((int(status) for _, status in rows if int(status)), int(bool(identity or "unverified" in pair)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--assert-line", type=int, default=70)
    p.add_argument("--caller-line", type=int, default=44)
    p.add_argument("--integrity-failed", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return 0
    if not a.out:
        p.error("--out is required")
    return read_pair(a.out,a.assert_line,a.caller_line,a.integrity_failed)


if __name__ == "__main__":
    sys.exit(main())

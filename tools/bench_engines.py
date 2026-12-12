#!/usr/bin/env python3
"""Interleave several bench-e2e JSON producers and print an honest markdown comparison.

Each --engine command prints needle.bench-e2e/1 JSON (needle bench-e2e --json or
tools/native_bench.py --json). Rounds alternate the engine order. For every
(threads, set, prompt) the per-round best is kept. Medians across rounds lead the
report; best observed total times appear in the per-prompt detail. Means are taken over the prompts every engine completed; failed
prompts are listed, never dropped silently. Decoded token counts and the
returned calls (normalized JSON) are compared across engines and every
mismatch is listed. Matched timings require the same measured token counts and calls.
Strict mode checks complete one-repeat reports before comparing rounds.
"""
import argparse
import json
import statistics
import subprocess
import sys

METRICS = ("total_ms", "decode_us_per_token", "prefill_tps")
HIGHER_IS_BETTER = ("prefill_tps",)
THREAD_ORDER = {"auto": 1000, "lib default": 1001}


def run_once(command, strict=False):
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stderr[-4000:], file=sys.stderr)
        if strict:
            raise SystemExit(f"failed: {' '.join(command)} (exit {completed.returncode})")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"failed: {' '.join(command)} (exit {completed.returncode})")


def thread_label(threads):
    if threads is None:
        return "lib default"
    if threads == 0:
        return "auto"
    return str(threads)


def thread_key(label):
    return THREAD_ORDER.get(label, int(label) if label.isdigit() else 999)


def fold(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: fold(v) for k, v in value.items()}
    if isinstance(value, list):
        return [fold(v) for v in value]
    return value


def normalize_calls(text, ordered=False):
    if text is None or text == "":
        return None
    try:
        calls = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return "unparseable: " + str(text)
    if not isinstance(calls, list) or any(not isinstance(c, dict) or not isinstance(c.get("name"), str)
                                         or not c["name"] or (c.get("arguments") is not None and not isinstance(c["arguments"], dict))
                                         for c in calls):
        return "unparseable: " + str(text)
    calls = [fold({"name": c["name"], "arguments": c.get("arguments") or {}}) for c in calls]
    if not ordered:
        calls.sort(key=lambda c: json.dumps(c, sort_keys=True))
    return json.dumps(calls, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def best_of(values, metric):
    if not values:
        return None
    return max(values) if metric in HIGHER_IS_BETTER else min(values)


def median_of(values, rounds=None):
    if rounds is not None and (len(values) != rounds or any(type(v) not in (int, float) or not 0 < v < float("inf") for v in values)):
        return None
    return statistics.median(values) if values else None


def strict_rows(document, label):
    def fail(message):
        raise SystemExit(f"strict benchmark {label}: {message}")

    def nonempty(parent, key):
        value = parent.get(key)
        if not isinstance(value, list) or not value or any(not isinstance(x, dict) for x in value):
            fail(f"missing, empty or invalid {key}")
        return value

    if not isinstance(document, dict) or document.get("schema") != "needle.bench-e2e/1":
        fail("unexpected report schema")
    if type(document.get("reps")) is not int or document["reps"] != 1:
        fail("requires --reps 1 in each producer to observe every measured call and token count")
    keys, threads = set(), set()
    for run in nonempty(document, "runs"):
        if "threads" not in run or run["threads"] is not None and (type(run["threads"]) is not int or run["threads"] < 0):
            fail("invalid threads row")
        thread = thread_label(run["threads"])
        if thread in threads:
            fail(f"duplicate threads row {thread!r}")
        threads.add(thread)
        names = set()
        for group in nonempty(run, "sets"):
            name = group.get("name")
            if not isinstance(name, str) or not name.strip():
                fail(f"invalid set name at threads {thread}")
            if name in names:
                fail(f"duplicate set {name!r} at threads {thread}")
            names.add(name)
            for prompt in nonempty(group, "prompts"):
                query = prompt.get("query")
                if not isinstance(query, str) or not query.strip():
                    fail(f"invalid query in {name!r}")
                key = (thread, name, query)
                if key in keys:
                    fail(f"duplicate prompt {key!r}")
                keys.add(key)
                failures = prompt.get("failures")
                if type(failures) is not int or failures != 0 or prompt.get("errors"):
                    fail(f"failed or uncounted prompt {key!r}: failures={failures!r}, errors={prompt.get('errors')!r}")
                stats = prompt.get("total_ms")
                best = stats.get("best") if isinstance(stats, dict) else None
                if type(best) not in (int, float) or not 0 < best < float("inf"):
                    fail(f"missing completed timing for {key!r}")
    return keys


def expected_game_rows():
    from native_bench import GAME_QUERIES
    return {("1", "game", query) for query in GAME_QUERIES}


def matched_work(entries):
    if any(e["failures"] or e["errors"] or e["varied"] or e["probed"] or e["unmeasured"] for e in entries):
        return False
    for field in ("prefill_tokens", "decode_tokens", "calls"):
        values = {one(e[field]) for e in entries}
        if len(values) != 1 or None in values:
            return False
        value = next(iter(values))
        if field == "calls":
            if value.startswith("unparseable:"):
                return False
        elif type(value) is not int or value < (1 if field == "prefill_tokens" else 0):
            return False
    return True


def collect(samples, name, document, single_row=None, strict=False):
    for run in document["runs"]:
        label = single_row or thread_label(run["threads"])
        for group in run["sets"]:
            for prompt in group["prompts"]:
                key = (label, group["name"], prompt["query"])
                entry = samples[name].setdefault(key, {"metrics": {m: [] for m in METRICS}, "failures": 0, "errors": [],
                                                       "decode_tokens": set(), "prefill_tokens": set(), "calls": set(), "varied": False, "probed": False, "unmeasured": False})
                entry["failures"] += prompt.get("failures", 0)
                errors = prompt.get("errors") or []
                entry["errors"].extend([errors] if isinstance(errors, str) else [e for e in errors if e])
                if prompt.get("decode_tokens_varied"):
                    entry["varied"] = True
                if prompt.get("decode_tokens_probed"):
                    entry["probed"] = True
                ran = (prompt.get("total_ms") or {}).get("best") is not None
                for metric in METRICS:
                    stats = prompt.get(metric) or {}
                    if strict and not isinstance(stats, dict):
                        continue
                    value = stats.get("best")
                    if value is not None:
                        entry["metrics"][metric].append(value)
                if ran:
                    for field in ("prefill_tokens", "decode_tokens"):
                        tokens = prompt.get(field)
                        if type(tokens) is int and tokens >= (1 if field == "prefill_tokens" else 0):
                            entry[field].add(tokens)
                        else:
                            entry["unmeasured"] = True
                    calls = normalize_calls(prompt.get("calls_json"), ordered=strict)
                    if calls and not calls.startswith("unparseable:"):
                        entry["calls"].add(calls)
                    else:
                        entry["unmeasured"] = True


def fmt(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def ratio(base, value, metric):
    if base is None or value is None or base == 0 or value == 0:
        return "n/a"
    return f"{(value / base if metric in HIGHER_IS_BETTER else base / value):.2f}x"


def one(values):
    return next(iter(values)) if len(values) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", action="append", nargs=2, metavar=("NAME", "COMMAND"), required=True,
                        help="engine name and a command line printing bench JSON; repeat for each engine, the first is the baseline")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--title", default="")
    parser.add_argument("--detail-threads", default="1", help="thread row for the per-prompt table")
    parser.add_argument("--single-row", help="label every engine's (single) thread configuration with this row name, "
                        "for product-default comparisons where the engines' defaults differ")
    parser.add_argument("--json", help="write the raw samples here")
    parser.add_argument("--strict", action="store_true", help="require matching complete prompt keys and --reps 1 in each producer")
    parser.add_argument("--strict-game", action="store_true", help="require every checked-in game prompt, exactly once per one-thread report")
    options = parser.parse_args()
    if options.strict_game:
        options.strict = True
    if options.single_row:
        options.detail_threads = options.single_row

    engines = [(name, command.split()) for name, command in options.engine]
    names = [name for name, _ in engines]
    if options.strict and (options.single_row or options.rounds < 1 or len(names) < 2 or len(set(names)) != len(names)):
        parser.error("--strict requires at least two distinct engines, at least one round, and no --single-row")
    samples = {name: {} for name in names}
    expected = expected_game_rows() if options.strict_game else None
    for round_index in range(options.rounds):
        order = engines if round_index % 2 == 0 else list(reversed(engines))
        for name, command in order:
            print(f"round {round_index + 1}/{options.rounds}: {name}", file=sys.stderr)
            document = run_once(command, strict=options.strict)
            if options.strict:
                label = f"round {round_index + 1} {name}"
                current = strict_rows(document, label)
                if expected is None:
                    expected = current
                elif current != expected:
                    raise SystemExit(f"strict benchmark {label}: mismatched prompts; "
                                     f"missing={sorted(expected-current)!r}, extra={sorted(current-expected)!r}")
            collect(samples, name, document, options.single_row, strict=options.strict)

    first_seen = {}
    for n in names:
        for k in samples[n]:
            first_seen.setdefault(k, len(first_seen))
    keys = sorted(first_seen, key=lambda k: (thread_key(k[0]), k[1], first_seen[k]))
    rows = sorted({(k[0], k[1]) for k in keys}, key=lambda r: (thread_key(r[0]), r[1]))
    queries = {}
    for label, set_name, query in keys:
        bucket = queries.setdefault((label, set_name), [])
        if query not in bucket:
            bucket.append(query)

    def entry(name, label, set_name, query):
        return samples[name].get((label, set_name, query))

    def completed(name, label, set_name, query):
        e = entry(name, label, set_name, query)
        return e is not None and bool(e["metrics"]["total_ms"])

    def present(name, label, set_name):
        return any(entry(name, label, set_name, q) is not None for q in queries[(label, set_name)])

    header = "| threads | set | prompts | " + " | ".join(names) + " | " + " | ".join(f"{n} vs {names[0]}" for n in names[1:]) + " |"
    rule = "|---|---|---|" + "---|" * (2 * len(names) - 1)
    lines = []
    if options.title:
        lines += [f"## {options.title}", ""]
    lines.append(f"Median of {options.rounds} interleaved rounds per prompt; means over the prompts that every engine present on the row completed "
                 "(column `prompts`). Ratios use those means, not fastest rounds. `n/a`: the engine has no such thread row "
                 "(needle-cs has no automatic thread count yet; `lib default` is an engine run without set_threads).")
    if options.strict:
        lines.append("For strict comparisons, `n/a` may also mean a prompt lacks a valid metric in one or more rounds. "
                     "The `prompts` count describes completed runs, not metric coverage.")
    lines.append("")

    matched_rows = []
    for metric in METRICS:
        lines += [f"### {metric}", "", header, rule]
        for label, set_name in rows:
            engines_here = [n for n in names if present(n, label, set_name)]
            common = [q for q in queries[(label, set_name)] if all(completed(n, label, set_name, q) for n in engines_here)]
            values = []
            for n in names:
                per_prompt = [median_of(entry(n, label, set_name, q)["metrics"][metric], options.rounds if options.strict else None) for q in common] if n in engines_here else []
                values.append(statistics.fmean(per_prompt) if common and per_prompt and None not in per_prompt else None)
            lines.append(f"| {label} | {set_name} | {len(common)}/{len(queries[(label, set_name)])} | " + " | ".join(fmt(v) for v in values)
                         + " | " + " | ".join(ratio(values[0], v, metric) for v in values[1:]) + " |")
            if metric == "total_ms" and len(engines_here) > 1:
                matched = [q for q in common if matched_work([entry(n, label, set_name, q) for n in engines_here])]
                matched_values = [statistics.fmean(median_of(entry(n, label, set_name, q)["metrics"]["total_ms"]) for q in matched)
                                  if n in engines_here and matched else None for n in names]
                matched_rows.append(f"| {label} | {set_name} | {len(matched)}/{len(queries[(label, set_name)])} | " + " | ".join(fmt(v) for v in matched_values)
                                    + " | " + " | ".join(ratio(matched_values[0], v, "total_ms") for v in matched_values[1:]) + " |")
        lines.append("")

    lines += ["### total_ms over matched work", "",
              "Only prompts where every engine reports the same measured prefill and decode token counts and normalized calls, with no failed, varied, or probed sample.", "", header, rule]
    lines += matched_rows or ["| (no row with two engines) |"]
    lines.append("")

    detail = options.detail_threads
    lines += [f"### Per prompt at threads {detail}: decoded tokens, median and best total ms", "",
              "| set | query | " + " | ".join(f"{n} dtok | {n} median ms | {n} best ms" for n in names) + " | same tokens | same calls |",
              "|---|---|" + "---|---|---|" * len(names) + "---|---|"]
    for label, set_name in rows:
        if label != detail:
            continue
        for q in queries[(label, set_name)]:
            cells, tokens, calls = [], set(), set()
            for n in names:
                e = entry(n, label, set_name, q)
                if e is None:
                    cells.append("n/a | n/a | n/a")
                    continue
                dtok = "/".join(str(t) for t in sorted(e["decode_tokens"])) or "-"
                if e["varied"]:
                    dtok += "~"
                if e["probed"]:
                    dtok += " (probe)"
                times = e["metrics"]["total_ms"]
                cells.append(f"{dtok} | {fmt(median_of(times)) if times else 'FAILED'} | {fmt(best_of(times, 'total_ms'))}")
                tokens.add(tuple(sorted(e["decode_tokens"])))
                calls.add(tuple(sorted(e["calls"])))
            lines.append(f"| {set_name} | {q} | " + " | ".join(cells) + f" | {'yes' if len(tokens) == 1 else 'NO'} | {'yes' if len(calls) == 1 else 'NO'} |")
    lines.append("")

    mismatches, failures = [], []
    for label, set_name, q in keys:
        present_names = [n for n in names if entry(n, label, set_name, q) is not None]
        ran = [n for n in present_names if completed(n, label, set_name, q)]
        calls = {n: entry(n, label, set_name, q)["calls"] for n in ran}
        tokens = {n: entry(n, label, set_name, q)["decode_tokens"] for n in ran}
        if len({tuple(sorted(v)) for v in calls.values()}) > 1 or any(len(v) > 1 for v in calls.values()):
            mismatches.append(f"- calls differ, threads {label} {set_name} \"{q}\": " + "; ".join(f"{n} `{' | '.join(sorted(v)) or 'none'}`" for n, v in calls.items()))
        if len({tuple(sorted(v)) for v in tokens.values()}) > 1:
            mismatches.append(f"- decoded tokens differ, threads {label} {set_name} \"{q}\": " + ", ".join(f"{n} {'/'.join(map(str, sorted(v))) or '-'}" for n, v in tokens.items()))
        for n in present_names:
            e = entry(n, label, set_name, q)
            if e["failures"]:
                failures.append(f"- {n} threads {label} {set_name} \"{q}\": {e['failures']} failed calls"
                                + (f" ({'; '.join(sorted(set(e['errors']))[:3])})" if e["errors"] else ""))
    lines += [f"### Mismatches between engines: {len(mismatches)}", ""] + (mismatches or ["none"]) + [""]
    lines += [f"### Failed prompts: {len(failures)}", ""] + (failures or ["none"]) + [""]
    print("\n".join(lines))

    if options.json:
        with open(options.json, "w") as handle:
            json.dump({n: {"|".join(k): {"metrics": v["metrics"], "failures": v["failures"], "decode_tokens": sorted(v["decode_tokens"]),
                                         "prefill_tokens": sorted(v["prefill_tokens"]), "calls": sorted(v["calls"]),
                                         "decode_tokens_varied": v["varied"], "decode_tokens_probed": v["probed"],
                                         "unmeasured_work": v["unmeasured"]}
                           for k, v in samples[n].items()} for n in names}, handle, indent=2)


if __name__ == "__main__":
    main()

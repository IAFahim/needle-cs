#!/usr/bin/env python3
"""Compare `needle eval --suite` and tools/eval_native.py reports on the 4.x acceptance suites.

Prints a markdown per-suite table for every engine, re-scores each report with
the Python rule (tools/eval_rule.py) to cross-check the C# scorer, and lists
every case where the engines' scored calls differ, with a best-guess cause.

usage: python3 tools/eval_compare.py needle-cs.json upstream.json [...] [--out report.md] [--suite name ...]
"""
import argparse
from math import isfinite
from struct import pack, unpack
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_rule  # noqa: E402


def keys(calls):
    return sorted(eval_rule.call_key(c) for c in calls)


def cause(a, b):
    if a.get("success", True) is False or b.get("success", True) is False:
        return "truncation (success false)"
    if keys(a["raw_calls"]) == keys(b["raw_calls"]):
        if a["negation"] != b["negation"]:
            return "negation"
        if bool(a["ungrounded"]) != bool(b["ungrounded"]):
            return "grounding"
        return "confidence gate"
    if a.get("repaired") or b.get("repaired"):
        return "repair"
    names_a = sorted(c["name"] for c in a["raw_calls"])
    names_b = sorted(c["name"] for c in b["raw_calls"])
    if not names_a or not names_b:
        if a.get("suppressed_calls") or b.get("suppressed_calls"):
            return "confidence (suppressed)"
        return "triggers (call vs no call)"
    if names_a != names_b:
        return "tool choice / call count"
    differing = set()
    for ca, cb in zip(sorted(a["raw_calls"], key=eval_rule.call_key), sorted(b["raw_calls"], key=eval_rule.call_key)):
        args_a, args_b = ca.get("arguments") or {}, cb.get("arguments") or {}
        differing |= {k for k in set(args_a) | set(args_b) if eval_rule.call_key({"v": args_a.get(k)}) != eval_rule.call_key({"v": args_b.get(k)})}
    if any("time" in k or "date" in k or "duration" in k for k in differing):
        return "dates/times"
    return "arguments (" + ", ".join(sorted(differing)) + ")"


def brief(case):
    text = json.dumps(case["got"], ensure_ascii=False, separators=(",", ":"))
    flags = []
    if case.get("gated"):
        flags.append(f"gated:{case['gated']} raw={json.dumps(case['raw_calls'], ensure_ascii=False, separators=(',', ':'))}")
    if case.get("negation"):
        flags.append("negation")
    if case.get("ungrounded"):
        flags.append("ungrounded=" + ",".join(case["ungrounded"]))
    if case.get("repaired"):
        flags.append("repaired")
    if case.get("suppressed_calls"):
        flags.append("suppressed=" + json.dumps(case["suppressed_calls"], ensure_ascii=False, separators=(",", ":")))
    if case.get("confidence") is not None:
        flags.append(f"conf {case['confidence']:.2f}")
    if not case.get("success", True):
        flags.append(f"success false: {case.get('error')}")
    return (text + (" (" + "; ".join(flags) + ")" if flags else "")).replace("|", "\\|")


def require_rows(rows, key, expected, label):
    index = {}
    for row in rows:
        identity = row[key]
        if identity in index:
            raise ValueError(f"{label}: duplicate {identity!r}")
        index[identity] = row
    missing, extra = expected - index.keys(), index.keys() - expected
    if missing or extra:
        raise ValueError(f"{label}: missing={sorted(missing)!r}, extra={sorted(extra)!r}")
    return index


def check_fields(label, reported, expected):
    for key, value in expected.items():
        actual = reported.get(key)
        if key == "critical_failed" and isinstance(actual, list):
            actual, value = sorted(actual), sorted(value)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{label}: {key}: reported {actual!r}, expected {value!r}")


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def check_case_shape(case, label, engine):
    for key in ("negation", "engine_failed"):
        if type(case[key]) is not bool:
            raise ValueError(f"{label}: {key} must be a Boolean")
    for key in ("raw_calls", "want", "got", "ungrounded"):
        if not isinstance(case[key], list):
            raise ValueError(f"{label}: {key} must be an array")
    if any(not isinstance(item, str) for item in case["ungrounded"]):
        raise ValueError(f"{label}: ungrounded must contain only strings")
    confidence = case["confidence"]
    if confidence is not None and not finite_number(confidence):
        raise ValueError(f"{label}: confidence must be null or a finite number")
    if engine == "needle-cs" and confidence is not None and not (
            0 <= confidence <= 1 and round(confidence * 10000) / 10000 == confidence):
        raise ValueError(f"{label}: confidence must be a probability rounded to four decimal places")


def needle_confidence_gates(confidence, threshold):
    if threshold <= 0:
        return (None,)
    if threshold > 1:
        return ("confidence",)
    def probability(bits):
        return unpack(">f", bits.to_bytes(4, "big"))[0]
    def reported(bits):
        return round(probability(bits) * 10000) / 10000
    nearest = int.from_bytes(pack(">f", threshold), "big")
    first_passing = nearest + (probability(nearest) < threshold)
    if confidence < reported(first_passing):
        return ("confidence",)
    if confidence > reported(first_passing - 1):
        return (None,)
    return (None, "confidence")


def scored_calls(case, report, label):
    raw, gate = case["raw_calls"], case["gated"]
    if not raw:
        gates = (None,)
    elif case["negation"] or case["ungrounded"]:
        gates = ("validation",)
    else:
        threshold, confidence = report["min_confidence"], case["confidence"]
        if report["engine"] == "needle-cs" and confidence is not None:
            gates = needle_confidence_gates(confidence, threshold)
        else:
            gates = ("confidence" if (confidence or 0) < threshold else None,)
    if gate not in gates:
        raise ValueError(f"{label}: gated: reported {gate!r}, expected one of {gates!r}")
    return [] if gate else raw


def verified_report(report, expected):
    engine = report["engine"]
    if not finite_number(report["min_confidence"]):
        raise ValueError(f"{engine}: min_confidence must be a finite number")
    suites = require_rows(report["suites"], "suite", expected.keys(), f"{engine}: suites")
    verified, indexed = [], {}
    for name, suite in suites.items():
        fixtures = expected[name]
        cases = require_rows(suite["cases"], "query", fixtures.keys(), f"{engine}: {name} cases")
        for query, case in cases.items():
            label, fixture = f"{engine}: {name}: {query}", fixtures[query]
            check_case_shape(case, label, engine)
            got = scored_calls(case, report, label)
            for key, calls in (("want", fixture["calls"]), ("got", got)):
                if not eval_rule.calls_equal(case[key], calls):
                    raise ValueError(f"{label}: {key} calls differ")
            ok = not case["engine_failed"] and eval_rule.calls_equal(got, fixture["calls"])
            check_fields(label, case, {"critical": fixture["critical"], "ok": ok})
        summary = eval_rule.summarize(name, list(cases.values()))
        check_fields(f"{engine}: {name}", suite,
                     {key: value for key, value in summary.items() if key not in ("suite", "cases")})
        verified.append(summary)
        indexed[name] = cases
    overall = eval_rule.overall(verified)
    check_fields(f"{engine}: overall", report["overall"], overall)
    return {**report, "suites": verified, "overall": overall}, indexed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--out")
    parser.add_argument("--suite", nargs="+", default=["all"], help="expected fixture suites (default: all)")
    options = parser.parse_args()
    fixtures = os.path.join(os.path.dirname(__file__), "..", "tests", "eval", "environments")
    expected = {suite["suite"]: {case["query"]: case for case in suite["cases"]}
                for suite in eval_rule.load_suites(fixtures, options.suite)}
    reports, indexed = [], []
    for path in options.reports:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        try:
            report, cases = verified_report(report, expected)
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            parser.error(f"{path}: {error}")
        reports.append(report)
        indexed.append(cases)

    lines = ["### 4.x acceptance suites (rule: passed >= round(0.9 n), no failed critical case)", ""]
    lines.append(" · ".join(f"{r['engine']}: threads {r['threads']}, date fact `{r['date']}`, confidence gate {r['min_confidence']}" for r in reports))
    lines.append("")
    lines.append(eval_rule.render_table(reports))
    lines.append("")

    lines.append("Scorer cross-check (every report re-scored with tools/eval_rule.py): all agree")
    lines.append("")

    if len(reports) >= 2:
        a, b = reports[0], reports[1]
        rows, causes = [], {}
        for suite_a in a["suites"]:
            name = suite_a["suite"]
            for query, ca in indexed[0][name].items():
                cb = indexed[1][name][query]
                if keys(ca["got"]) == keys(cb["got"]) and ca["ok"] == cb["ok"]:
                    continue
                why = cause(ca, cb)
                causes[why.split(" (")[0]] = causes.get(why.split(" (")[0], 0) + 1
                rows.append(f"| {suite_a['suite']} | {ca['query']}{' (critical)' if ca['critical'] else ''} | {'ok' if ca['ok'] else 'FAIL'} {brief(ca)} | {'ok' if cb['ok'] else 'FAIL'} {brief(cb)} | {why} |")
        lines.append(f"### Cases where {a['engine']} and {b['engine']} disagree: {len(rows)}")
        lines.append("")
        if causes:
            lines.append("By cause: " + ", ".join(f"{k} {v}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1])))
            lines.append("")
            lines.append(f"| suite | query | {a['engine']} | {b['engine']} | likely cause |")
            lines.append("|---|---|---|---|---|")
            lines.extend(rows)
        lines.append("")
        tokens = []
        for suite_a in a["suites"]:
            suite_b = next(s for s in b["suites"] if s["suite"] == suite_a["suite"])
            def total(s, k, digits=0):
                values = [c.get(k) for c in s["cases"]]
                return "n/a" if any(v is None for v in values) else f"{sum(values):.{digits}f}"
            tokens.append(f"| {suite_a['suite']} | {total(suite_a, 'decode_tokens')} | {total(suite_b, 'decode_tokens')} | {total(suite_a, 'wall_ms')} | {total(suite_b, 'wall_ms')} |")
        lines.append(f"Decoded tokens and wall time per suite (sum over 32 cases; informational, see the speed benchmark for timing; the 4.x envelope reports no token counts)")
        lines.append("")
        lines.append(f"| suite | {a['engine']} decode tok | {b['engine']} decode tok | {a['engine']} ms | {b['engine']} ms |")
        lines.append("|---|---|---|---|---|")
        lines.extend(tokens)

    text = "\n".join(lines)
    print(text)
    if options.out:
        with open(options.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

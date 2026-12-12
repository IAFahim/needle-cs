import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench_engines as bench


def report(threads=1, query="go", prefill=8, decode=9, *, failures=0, varied=False, probed=False, calls="[]"):
    return {
        "schema": "needle.bench-e2e/1", "reps": 1,
        "runs": [{"threads": threads, "sets": [{"name": "game", "prompts": [
            {"query": query, "prefill_tokens": prefill, "decode_tokens": decode, "decode_tokens_varied": varied,
             "decode_tokens_probed": probed, "calls_json": calls, "errors": [], "failures": failures,
             "total_ms": {"best": 2.0}, "prefill_tps": {"best": 500.0}}
        ]}]}],
    }


def compare(reports, strict=True, rounds=1, strict_game=False):
    args = ["bench_engines.py", "--rounds", str(rounds), "--engine", "one", "one", "--engine", "two", "two"]
    if strict_game:
        args.append("--strict-game")
    elif strict:
        args.append("--strict")
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder) / "raw.json"
        with patch.object(sys, "argv", args + ["--json", str(p)]), patch.object(bench, "run_once", side_effect=reports), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            bench.main()
        return out.getvalue(), json.loads(p.read_text())


def matched(text):
    return text.split("### total_ms over matched work", 1)[1].split("### Per prompt", 1)[0]


class StrictBenchTests(unittest.TestCase):
    def test_nonzero_valid_json_is_rejected_only_in_strict(self):
        producer = [sys.executable, "-c", "import sys; print('{}'); sys.exit(2)"]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.run_once(producer), {})
            with self.assertRaisesRegex(SystemExit, "exit 2"):
                bench.run_once(producer, strict=True)

    def test_completeness_and_clean_timings_are_mandatory(self):
        for make, reason in [
            (lambda: {"schema": "needle.bench-e2e/1", "reps": 1, "runs": []}, "invalid runs"),
            (lambda: {**report(), "reps": 2}, "requires --reps 1"),
            (lambda: report(failures=1), "failed or uncounted"),
        ]:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(SystemExit, reason):
                    compare([report(), make()])
        for level in ["runs", "sets", "prompts"]:
            bad = report()
            items = (bad["runs"] if level == "runs" else bad["runs"][0]["sets"] if level == "sets"
                     else bad["runs"][0]["sets"][0]["prompts"])
            items.append(items[0].copy())
            with self.subTest(duplicate=level):
                with self.assertRaisesRegex(SystemExit, "duplicate"):
                    compare([report(), bad])
        bad = report()
        bad["runs"][0]["sets"][0]["prompts"][0]["total_ms"] = {"best": float("nan")}
        with self.assertRaisesRegex(SystemExit, "missing completed timing"):
            compare([report(), bad])

    def test_shape_must_match_across_engines_and_later_rounds(self):
        with self.assertRaisesRegex(SystemExit, "round 1 two: mismatched prompts"):
            compare([report(), report(query="different")])
        with self.assertRaisesRegex(SystemExit, "round 2 two: mismatched prompts"):
            compare([report(), report(), report(threads=2), report()], rounds=2)
        text, _ = compare([report(threads=1), report(threads=2)], strict=False)
        self.assertIn("### total_ms", text)

    def test_game_rejects_same_missing_prompt_on_both_engines(self):
        from native_bench import GAME_QUERIES
        complete = report()
        prompts = complete["runs"][0]["sets"][0]["prompts"]
        prompts[:] = [{**prompts[0], "query": q} for q in GAME_QUERIES]
        compare([complete, complete], strict_game=True)
        prompts.pop()
        with self.assertRaisesRegex(SystemExit, "mismatched prompts; missing="):
            compare([complete, complete], strict_game=True)

    def test_behavior_difference_report_is_successful_but_not_matched(self):
        original = '[{"name":"move","arguments":{"x":1}}]'
        changed = '[{"name":"move","arguments":{"x":2}}]'
        text, _ = compare([report(calls=original), report(calls=changed)])
        self.assertIn("calls differ", text)
        self.assertIn("| 1 | game | 0/1 |", matched(text))
        same1 = '[{"name":"move"},{"name":"stop"}]'
        same2 = '[{"name":"stop"},{"name":"move"}]'
        text, _ = compare([report(calls=same1), report(calls=same2)])
        self.assertIn("| 1 | game | 0/1 |", matched(text))

    def test_single_fast_round_does_not_mask_four_slower_rounds(self):
        def at(ms):
            value = report()
            value["runs"][0]["sets"][0]["prompts"][0]["total_ms"]["best"] = ms
            return value

        text, _ = compare([at(t) for t in (9, 8, 30, 9, 9, 30, 30, 9, 9, 30)], rounds=5)
        self.assertIn("| 1 | game | 1/1 | 9.0 | 30.0 | 0.30x |", matched(text))
        self.assertIn("| game | go | 9 | 9.0 | 9.0 | 9 | 30.0 | 8.0 | yes | yes |", text)

    def test_strict_secondary_rate_requires_all_rounds_per_prompt(self):
        def at(rate):
            doc = report()
            p = doc["runs"][0]["sets"][0]["prompts"][0]
            p["prefill_tps"] = {"best": rate}
            return doc

        for rates, strict, expected in [
            ([1000, None, None], True, "n/a | n/a"),
            ([None, None, None], True, "n/a | n/a"),
            ([1000, 500, 500], True, "500.0 | 1.00x"),
            ([1000, None, None], False, "1000.0 | 2.00x"),
        ]:
            with self.subTest(rates=rates, strict=strict):
                a, b, c = map(at, rates)
                text, _ = compare([report(), a, b, report(), report(), c], strict=strict, rounds=3)
                self.assertEqual("not metric coverage" in text, strict)
                rates_table = text.split("### prefill_tps", 1)[1].split("###", 1)[0]
                self.assertIn(f"| 1 | game | 1/1 | 500.0 | {expected} |", rates_table)
                self.assertIn("| 1 | game | 1/1 | 2.0 | 2.0 | 1.00x |", matched(text))

    def test_strict_malformed_rate_slot_preserves_matched_total(self):
        for value in (123, [500], "500", True):
            with self.subTest(value=value):
                bad = report()
                bad["runs"][0]["sets"][0]["prompts"][0]["prefill_tps"] = value
                text, _ = compare([report(), bad])
                rates_table = text.split("### prefill_tps", 1)[1].split("###", 1)[0]
                self.assertIn("| 1 | game | 1/1 | 500.0 | n/a | n/a |", rates_table)
                self.assertIn("| 1 | game | 1/1 | 2.0 | 2.0 | 1.00x |", matched(text))

    def test_only_measured_equal_stable_completed_work_matches(self):
        text, _ = compare([report(), report()])
        self.assertIn("| 1 | game | 1/1 |", matched(text))
        for key, value in [("prefill", 4), ("prefill", None), ("decode", 10), ("varied", True),
                           ("probed", True), ("calls", '{"not":"an array"}')]:
            with self.subTest(key=key, value=value):
                text, raw = compare([report(), report(**{key: value})])
                self.assertIn("| 1 | game | 0/1 |", matched(text))
                if key == "probed":
                    self.assertTrue(raw["two"]["1|game|go"]["decode_tokens_probed"])
                    self.assertIn("9 (probe)", text)
        text, _ = compare([report(), report(), report(prefill=None), report()], rounds=2)
        self.assertIn("| 1 | game | 0/1 |", matched(text))
        text, _ = compare([report(), report(), report(prefill=7), report()], rounds=2)
        self.assertIn("| 1 | game | 0/1 |", matched(text))


if __name__ == "__main__":
    unittest.main()

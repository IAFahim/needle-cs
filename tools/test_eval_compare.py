import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import eval_compare
import eval_rule


CALL = {"name": "lights", "arguments": {"on": True}}
SUITE = {
    "suite": "smart_home",
    "cases": [
        {"query": "Turn the lights on.", "category": "activation", "critical": False, "calls": [CALL]},
        {"query": "Do not turn the lights on.", "category": "negation", "critical": True, "calls": []},
    ],
}


def make_report(name, fixtures=(SUITE,), response_for=None):
    suites = []
    for fixture in fixtures:
        cases = []
        for case in fixture["cases"]:
            calls = case["calls"] if response_for is None else response_for(case)
            cases.append(eval_rule.score_case(case, {"function_calls": calls, "confidence": 1}, 0, 5))
        suites.append(eval_rule.summarize(fixture["suite"], cases))
    return {"engine": name, "threads": 4, "date": "2026-12-10 Thu 14:30", "min_confidence": 0,
            "suites": suites, "overall": eval_rule.overall(suites)}


def replace_cases(report, cases):
    report["suites"][0] = eval_rule.summarize(SUITE["suite"], cases)
    report["overall"] = eval_rule.overall(report["suites"])


def compare(a, b, fixtures=(SUITE,), options=()):
    out, err = io.StringIO(), io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        first, second = (Path(folder) / filename for filename in ("a.json", "b.json"))
        first.write_text(json.dumps(a), encoding="utf-8")
        second.write_text(json.dumps(b), encoding="utf-8")
        selected = (contextlib.nullcontext() if fixtures is None
                    else patch.object(eval_rule, "load_suites", return_value=fixtures))
        with selected, patch.object(sys, "argv", ["eval_compare.py", str(first), str(second), *options]), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = eval_compare.main()
            except SystemExit as e:
                code = e.code
    return code, out.getvalue(), err.getvalue()


class EvalCompareTests(unittest.TestCase):
    def test_omitted_critical_case_rejected_even_if_both_reports_omit_it(self):
        a, b = make_report("reference"), make_report("candidate")
        replace_cases(b, b["suites"][0]["cases"][:1])
        code, out, err = compare(a, b)
        self.assertNotEqual(code, 0, "2→1 omission of a critical case asserted agreement")
        self.assertIn("missing=['Do not turn the lights on.']", err)
        self.assertNotIn("disagree: 0", out)
        replace_cases(a, a["suites"][0]["cases"][:1])
        self.assertNotEqual(compare(a, b)[0], 0)

    def test_missing_duplicate_and_extra_suite_or_case_rejected(self):
        for kind in ("missing suite", "duplicate suite", "extra suite", "duplicate case", "extra case"):
            with self.subTest(kind=kind):
                a, b = make_report("reference"), make_report("candidate")
                suites = b["suites"]
                cases = suites[0]["cases"]
                if kind == "missing suite":
                    suites.clear()
                elif kind == "duplicate suite":
                    suites.append(suites[0])
                elif kind == "extra suite":
                    suites.append(eval_rule.summarize("foreign_suite", cases))
                elif kind == "duplicate case":
                    replace_cases(b, [cases[0], cases[0]])
                else:
                    replace_cases(b, [*cases, {**cases[0], "query": "A case outside the fixture."}])
                b["overall"] = eval_rule.overall(b["suites"])
                code, _, err = compare(a, b)
                self.assertNotEqual(code, 0)
                self.assertIn(kind.split()[0], err)

    def test_complete_reordered_pair_compares_by_query_not_position(self):
        a, b = make_report("reference"), make_report("candidate")
        b["suites"][0]["cases"].reverse()
        code, out, _ = compare(a, b)
        self.assertEqual(code, 0)
        self.assertIn("Cases where reference and candidate disagree: 0", out)

    def test_complete_nonidentical_outputs_are_still_a_behavior_difference(self):
        a, b = make_report("reference"), make_report("candidate", response_for=lambda _: [])
        code, out, _ = compare(a, b)
        self.assertEqual(code, 0, "a valid difference report is informational, not a scorer failure")
        self.assertIn("Scorer cross-check (every report re-scored with tools/eval_rule.py): all agree", out)
        self.assertIn("Cases where reference and candidate disagree: 1", out)
        self.assertIn("Turn the lights on.", out)
        self.assertIn("triggers (call vs no call)", out)

    def test_default_checks_all_checked_in_cases_and_explicit_subset_is_supported(self):
        fixtures = eval_rule.load_suites(Path(__file__).resolve().parents[1] / "tests/eval/environments", ["all"])
        a, b = make_report("reference", fixtures), make_report("candidate", fixtures)
        self.assertEqual(compare(a, b, None)[0], 0)
        b["suites"][0]["cases"].pop()
        self.assertNotEqual(compare(a, b, None)[0], 0)
        a, b = make_report("reference", fixtures[:1]), make_report("candidate", fixtures[:1])
        self.assertEqual(compare(a, b, None, ["--suite", eval_rule.SUITES[0]])[0], 0)
        self.assertNotEqual(compare(a, b, None)[0], 0)


if __name__ == "__main__":
    unittest.main()

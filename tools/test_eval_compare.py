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
    def test_string_false_cannot_forge_a_validated_critical_case(self):
        a = make_report("reference")
        b = make_report("candidate", response_for=lambda _: [CALL])
        cases = b["suites"][0]["cases"]
        cases[1].update(negation="false", gated="validation", got=[], ok=True)
        replace_cases(b, cases)
        code, out, err = compare(a, b)
        self.assertEqual(code, 2)
        self.assertIn("negation", err)
        self.assertEqual(out, "")

    def test_malformed_scoring_fields_are_rejected(self):
        a = make_report("reference")
        for key, value in (
                ("negation", None), ("ungrounded", ""), ("ungrounded", [False]),
                ("raw_calls", ""), ("want", {}), ("got", ""),
                ("engine_failed", 0), ("confidence", True), ("confidence", "0.5"),
                ("confidence", float("nan")), ("confidence", float("inf")),
                ("min_confidence", None), ("min_confidence", False),
                ("min_confidence", "0"), ("min_confidence", float("nan")),
                ("min_confidence", float("-inf"))):
            with self.subTest(key=key, value=value):
                b = make_report("candidate")
                target = b if key == "min_confidence" else b["suites"][0]["cases"][1]
                target[key] = value
                code, out, err = compare(a, b)
                self.assertEqual(code, 2)
                self.assertIn(key, err)
                self.assertEqual(out, "")

    def test_report_cannot_supply_its_own_answer_key(self):
        for planted in ("want", "critical", "got", "ok"):
            with self.subTest(planted=planted):
                a = make_report("reference")
                b = make_report("candidate", response_for=lambda _: [CALL])
                case = b["suites"][0]["cases"][1]
                if planted == "want":
                    case.update(want=[CALL], ok=True)
                elif planted == "critical":
                    case["critical"] = False
                elif planted == "got":
                    case["got"] = []
                else:
                    case["ok"] = True
                replace_cases(b, b["suites"][0]["cases"])
                code, out, err = compare(a, b)
                self.assertNotEqual(code, 0)
                self.assertIn(planted, err)
                self.assertNotIn("all agree", out)

    def test_totals_and_critical_failure_names_are_verified(self):
        a = make_report("reference")
        for name, key, wrong in (
                ("suite", "passed", 2), ("suite", "n", 12), ("suite", "need", 0),
                ("suite", "pass", True), ("suite", "critical_failures", 0),
                ("suite", "critical_failed", ["wrong case"]), ("overall", "passed", 2),
                ("overall", "n", 12), ("overall", "suites_passed", 1),
                ("overall", "suites", 6), ("overall", "all_passed", True)):
            with self.subTest(name=name, key=key):
                b = make_report("candidate", response_for=lambda _: [CALL])
                summary = b["overall"] if name == "overall" else b["suites"][0]
                summary[key] = wrong
                code, out, err = compare(a, b)
                self.assertNotEqual(code, 0)
                self.assertIn(key, err)
                self.assertNotIn("all agree", out)

    def test_suite_and_overall_totals_do_not_replace_actual_rows(self):
        a = make_report("reference", response_for=lambda _: [CALL])
        self.assertIn("1/2 | 1 | FAIL", compare(a, a)[1])
        suite = a["suites"][0]
        suite.update(passed=2, critical_failed=[], critical_failures=0)
        suite["pass"] = True
        a["overall"] = eval_rule.overall([suite])
        code, out, _ = compare(a, a)
        self.assertNotEqual(code, 0)
        self.assertNotIn("2/2 | 0 | PASS", out)

    def test_gating_must_follow_reported_validation_and_confidence(self):
        for engine, threshold, conf, negated, gate, valid in (
                ("candidate", 0.5, 0.8, False, "validation", False),
                ("candidate", 0.5, 0.8, True, None, False),
                ("candidate", 0.5, 0.2, True, "confidence", False),
                ("candidate", 0.5, 0.8, False, "confidence", False),
                ("candidate", 0.5, 0.2, False, None, False),
                ("candidate", 0.5, 0.8, True, "validation", True),
                ("candidate", 0.5, None, False, "confidence", True),
                ("candidate", 0.5, 0.5, False, "confidence", False),
                ("needle-cs", 0.03125, 0.0312, False, None, True),
                ("needle-cs", 0.0312500001, 0.0312, False, None, False),
                ("needle-cs", 0.5, 0.4999, False, None, False),
                ("needle-cs", 0.5, 0.5, False, "confidence", True),
                ("needle-cs", 0.5, 0.5, False, None, True),
                ("needle-cs", 0, 0.0, False, "confidence", False),
                ("needle-cs", 0.03125, 0.0312, False, "confidence", True),
                ("needle-cs", 0.03125, 0.0313, False, None, True),
                ("needle-cs", 0.50005, 0.5, False, None, False),
                ("needle-cs", 0.00001, 0.0, False, None, True),
                ("needle-cs", -0.03125, 0.0, False, "confidence", False),
                ("needle-cs", 1.00001, 1.0, False, None, False)):
            with self.subTest(engine=engine, threshold=threshold, conf=conf, negated=negated, gate=gate):
                a, b = make_report("reference"), make_report(engine)
                b["min_confidence"] = threshold
                case = b["suites"][0]["cases"][0]
                case.update(confidence=conf, negation=negated, gated=gate, got=[] if gate else [CALL], ok=not gate)
                replace_cases(b, b["suites"][0]["cases"])
                code, _, err = compare(a, b)
                self.assertEqual(code == 0, valid, err)

    def test_needle_confidence_format_is_checked_even_when_it_does_not_choose_the_gate(self):
        a = make_report("reference")
        for raw, gate in (([], None), ([CALL], "validation")):
            for value in (0.50001, -0.1, 1.1):
                with self.subTest(gate=gate, value=value):
                    b = make_report("needle-cs")
                    case = b["suites"][0]["cases"][1]
                    case.update(raw_calls=raw, negation=bool(raw), gated=gate, confidence=value)
                    code, out, err = compare(a, b)
                    self.assertEqual(code, 2)
                    self.assertIn("confidence", err)
                    self.assertEqual(out, "")
                    b["engine"] = "upstream"
                    self.assertEqual(compare(a, b)[0], 0)

    def test_rounded_needle_confidence_cannot_hide_a_critical_call(self):
        a, b = make_report("reference"), make_report("needle-cs")
        b["min_confidence"] = 0.03125
        cases = b["suites"][0]["cases"]
        case = cases[1]
        case.update(raw_calls=[CALL], confidence=0.0313, gated="confidence", got=[], ok=True)
        replace_cases(b, cases)
        code, out, err = compare(a, b)
        self.assertEqual(code, 2)
        self.assertIn("gated", err)
        self.assertEqual(out, "")
        case.update(gated=None, got=[CALL], ok=False)
        replace_cases(b, cases)
        code, out, _ = compare(a, b)
        self.assertEqual(code, 0)
        self.assertIn("1/2 | 1 | FAIL", out)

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

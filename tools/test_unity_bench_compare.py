import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class UnityBenchCompareTests(unittest.TestCase):
    def test_all_polls_row_never_redefines_the_legacy_target(self):
        script = Path(__file__).with_name("unity-bench-compare.py")
        report = {"schema": "needle.unity-gamepath/1", "asks": 40, "threads": 1,
                  "main_thread_us_per_ask": {"p50": 2, "p99": 9, "max": 9, "n": 40},
                  "targets": {"main_thread_us_per_ask_p99": {"target": 20, "measured": 9, "met": True}}}
        with tempfile.TemporaryDirectory() as folder:
            path, run = (Path(folder) / name for name in ("gamepath.json", "run.json"))
            run.write_text('{"schema":"needle.bench-e2e/1","runs":[]}', encoding="utf-8")

            def render():
                path.write_text(json.dumps(report), encoding="utf-8")
                return subprocess.check_output([sys.executable, str(script), "--gamepath", str(path), str(run)], text=True)

            legacy = render()
            target = "| main-thread us per ask | 2 | 9 | 9 | p99 at most 20 us: met |"
            self.assertEqual(legacy.count(target), 1)
            self.assertNotIn("submit + all polls", legacy)
            for n, p99, cells in ((40, 12, "5 | 12 | 12"), (40, 23, "5 | 23 | 23"), (39, 23, "n/a | n/a | n/a")):
                with self.subTest(n=n, p99=p99):
                    stats = {"p50": 5, "p99": p99, "max": p99, "n": n}
                    report["poll_breakdown"] = {"submit_and_all_polls_us_per_ask": stats}
                    row = f"| submit + all polls, us per ask | {cells} | |"
                    self.assertEqual(render(), legacy.replace(target, target + "\n" + row))

            report["asks"] = 104
            report["main_thread_us_per_ask"]["n"] = 104
            del report["poll_breakdown"]
            legacy = render()
            stats = {"p50": 8, "p99": 35, "max": 80, "n": 104}
            report["poll_breakdown"] = {"submit_and_all_polls_us_per_ask": stats}
            row = "| submit + all polls, us per ask | 8 | 35 | 80 | |"
            self.assertEqual(render(), legacy.replace(target, target + "\n" + row))


if __name__ == "__main__":
    unittest.main()

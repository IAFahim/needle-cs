from contextlib import redirect_stdout
import io
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_crossover as crossover


class NativeReportTests(unittest.TestCase):
    def test_nonfinite_repeat_cannot_publish_a_report(self):
        rows = np.ones((3, crossover.DIM), dtype=np.float32)
        reference = SimpleNamespace(encode=lambda pcm: {"encoder": rows})
        lib = SimpleNamespace(needle_load=lambda blob, size: 0)
        with tempfile.TemporaryDirectory() as folder:
            model, report = (Path(folder) / name for name in ("model", "report.json"))
            model.write_bytes(b"offline fixture")
            args = ["native_crossover.py", "--clips", "test", "--out", str(report)]
            repeat = rows.copy()
            repeat[0, 0] += 0.25
            with patch.object(sys, "argv", args), patch.multiple(
                crossover, CACT=model, locate_library=lambda: "fixture", bind=lambda path: lib,
                Cact=lambda path: None, Whistle=lambda cact, quant: reference,
                read_wav=lambda path, limit: rows[0], native_frames=lambda lib, pcm: next(frames),
            ):
                frames = iter((rows, rows, repeat))
                with redirect_stdout(io.StringIO()):
                    crossover.main()
                original = report.read_bytes()
                self.assertEqual(json.loads(original)["native_determinism"]["max_abs_diff"], 0.25)
                args[2] = "test,test"
                frames = iter((repeat, rows, rows, repeat))
                with redirect_stdout(io.StringIO()):
                    crossover.main()
                self.assertEqual(report.read_bytes(), original)
                for prior in (None, original):
                    for clips, value in product(("test", "test,test"), (np.nan, np.inf, -np.inf)):
                        with (
                            self.subTest(existing=prior is not None, value=value, clips=clips),
                            redirect_stdout(io.StringIO()) as output,
                            np.errstate(invalid="ignore"),
                        ):
                            if prior is None:
                                report.unlink(missing_ok=True)
                            else:
                                report.write_bytes(prior)
                            repeat[0, 0] = value
                            args[2] = clips
                            frames = iter((rows, rows, repeat) if clips == "test" else (repeat, rows, rows, rows))
                            with self.assertRaisesRegex(ValueError, "Out of range float"):
                                crossover.main()
                            self.assertEqual(output.getvalue(), "")
                            self.assertEqual(report.read_bytes() if report.exists() else None, prior)


if __name__ == "__main__":
    unittest.main()

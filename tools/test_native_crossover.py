from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_crossover as crossover
from native_crossover import compare


class NativeCrossoverTests(unittest.TestCase):
    def test_three_nonempty_frames_produce_strict_json(self):
        reference = np.ones((3, 2))
        for name in ("clip", "managed_vs_numpy", "managed_vs_native"):
            with self.subTest(name=name):
                report = compare(name, 2 * reference, reference)
                json.dumps(report, allow_nan=False)
                self.assertEqual(report["frames"], 3)
                self.assertAlmostEqual(report["rel_err_pct"], 100.0)
                self.assertAlmostEqual(report["mean_cosine"], 1.0)
                for group in ("quiet", "mid", "loud"):
                    self.assertAlmostEqual(report[f"{group}_tercile_err_pct"], 100.0)

    def test_shape_mismatch_cannot_broadcast_away(self):
        for left, right in (((1, 512), (7, 512)), ((7, 512), (1, 512)), ((3, 1), (3, 2))):
            with self.subTest(left=left, right=right):
                with self.assertRaisesRegex(ValueError, r"managed_vs_numpy: shape .* vs .*"):
                    compare("managed_vs_numpy", np.ones(left), np.ones(right))

    def test_undersized_or_malformed_frame_arrays_do_not_form_a_report(self):
        for shape in ((0, 512), (1, 512), (2, 512), (3, 0), (3,), (3, 2, 1)):
            with self.subTest(shape=shape):
                frame = np.ones(shape)
                with self.assertRaisesRegex(ValueError, "three nonempty frames for terciles"):
                    compare("clip", frame, frame)


    def test_managed_dump_rejects_partial_frame_bytes_before_report(self):
        rows = np.ones((3, crossover.DIM), dtype=np.float32)
        reference = SimpleNamespace(encode=lambda pcm: {"encoder": rows})
        lib = SimpleNamespace(needle_load=lambda blob, size: 0)
        with tempfile.TemporaryDirectory() as folder:
            model, managed, report = (Path(folder) / name for name in ("model", "managed", "report.json"))
            model.write_bytes(b"offline fixture")
            args = ["native_crossover.py", "--clips", "test", "--managed", str(managed), "--out", str(report)]
            with patch.object(sys, "argv", args), patch.multiple(
                crossover, CACT=model, locate_library=lambda: "fixture", bind=lambda path: lib,
                Cact=lambda path: None, Whistle=lambda cact, quant: reference,
                read_wav=lambda path, limit: None, native_frames=lambda lib, pcm: rows,
            ):
                managed.write_bytes(rows.tobytes())
                with redirect_stdout(io.StringIO()):
                    crossover.main()
                original = report.read_bytes()
                self.assertEqual(json.loads(original)["managed_vs_native"]["rel_err_pct"], 0.0)
                for size in (1, 2, 3):
                    with self.subTest(trailing=size), redirect_stdout(io.StringIO()) as output:
                        managed.write_bytes(rows.tobytes() + bytes(size))
                        with self.assertRaisesRegex(ValueError, "partial float32 frame"):
                            crossover.main()
                        self.assertEqual(output.getvalue(), "")
                        self.assertEqual(report.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()

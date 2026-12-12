from contextlib import redirect_stdout
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

import numpy as np

import native_crossover as crossover


class NativeDeterminismTests(unittest.TestCase):
    def test_repeat_count_mismatch_cannot_broadcast_to_zero(self):
        rows = np.ones((7, crossover.DIM), dtype=np.float32)
        args = ["native_crossover.py", "--clips", "test", "--out", "report.json"]
        lib = SimpleNamespace(needle_load=lambda blob, size: 0)
        reference = SimpleNamespace(encode=lambda pcm: {"encoder": rows})
        for left, right in ((1, 7), (7, 1)):
            frames = iter((rows, rows[:left], rows[:right]))
            files = mock_open(read_data=b"offline fixture")
            with (
                self.subTest(left=left, right=right),
                patch.object(sys, "argv", args),
                patch.object(crossover, "open", files, create=True),
                redirect_stdout(io.StringIO()) as output,
                patch.multiple(
                    crossover, locate_library=lambda: "fixture", bind=lambda path: lib,
                    Cact=lambda path: None, Whistle=lambda cact, quant: reference,
                    read_wav=lambda path, limit: rows[0], native_frames=lambda lib, pcm: next(frames),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "native_determinism: shape"):
                    crossover.main()
                self.assertEqual(output.getvalue(), "")
                files.assert_called_once_with(crossover.CACT, "rb")


if __name__ == "__main__":
    unittest.main()

from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import native_crossover as crossover


class NativeTestPcmHistoryTests(unittest.TestCase):
    def run_report(self, clips, audio, replies, managed=None, output=True):
        prior = '{"existing":true}'
        report, stdout = io.StringIO(prior), io.StringIO()
        opens, pcms, seen = [], [], []
        audio, replies = iter(audio), iter(replies)

        def read_wav(path, limit):
            name, value, frames = next(audio)
            self.assertEqual(Path(path).name, name + ".wav")
            pcm = np.full(4, value, dtype=np.float32)
            pcms.append((pcm, frames))
            return pcm

        def encode(pcm):
            frames = next(rows for buf, rows in pcms if buf is pcm)
            return {"encoder": np.ones((frames, crossover.DIM), dtype=np.float32)}

        def native_frames(_, pcm):
            index, frames, *drift = next(replies)
            self.assertIs(pcm, pcms[index][0])
            seen.append(frames)
            result = np.ones((frames, crossover.DIM), dtype=np.float32)
            if drift:
                result[-1, 0] += drift[0]
            return result

        def open_file(path, mode):
            opens.append((path, mode))
            if (path, mode) == ("fixture.cact", "rb"):
                return io.BytesIO(b"offline fixture")
            self.assertEqual((path, mode), ("report.json", "w"))
            report.seek(0)
            report.truncate()
            return nullcontext(report)

        def fromfile(path, dtype):
            self.assertEqual(path, "managed.f32")
            data = np.ones((managed[1], crossover.DIM), dtype=np.float32)
            return np.frombuffer(data.tobytes(), dtype=dtype)

        args = ["native_crossover.py", "--clips", clips]
        if output:
            args += ["--out", "report.json"]
        if managed:
            args += ["--managed", "managed.f32", "--managed-clip", managed[0]]
        error = None
        lib = SimpleNamespace(needle_load=lambda data, size: 0)
        with patch.object(sys, "argv", args), redirect_stdout(stdout), patch.object(np, "fromfile", fromfile), patch.multiple(
            crossover, CACT="fixture.cact", open=open_file, create=True,
            locate_library=lambda: "fixture", bind=lambda path: lib, Cact=lambda path: None,
            Whistle=lambda cact, quant: SimpleNamespace(encode=encode), read_wav=read_wav, native_frames=native_frames,
        ):
            try:
                crossover.main()
            except ValueError as exc:
                error = exc
        return SimpleNamespace(error=error, report=report.getvalue(), stdout=stdout.getvalue(), opens=opens, seen=seen, prior=prior)

    def assert_refused(self, result, before, after, repeat_shapes=None):
        self.assertEqual(result.opens, [("fixture.cact", "rb")])
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.report, result.prior)
        self.assertIsInstance(result.error, ValueError)
        expected = [f"native_determinism: same test PCM returned {before} and {after} frames"]
        if repeat_shapes:
            expected.append(f"native_determinism: shape {repeat_shapes[0]} vs {repeat_shapes[1]}")
        self.assertIn(str(result.error), expected)

    def test_both_repeats_must_match_the_prior_test_clip(self):
        for first, second in ((1, 1), (7, 1), (1, 7)):
            for output in (False, True):
                with self.subTest(first=first, second=second, output=output):
                    result = self.run_report("test", [("test", 1, 7)], [(0, 7), (0, first), (0, second)], output=output)
                    shapes = ((first, crossover.DIM), (second, crossover.DIM)) if first != second else None
                    self.assert_refused(result, 7, 1, repeat_shapes=shapes)

    def test_same_pcm_rereads_cannot_overwrite_earlier_counts(self):
        for repeat in (6, 7):
            with self.subTest(repeat=repeat):
                result = self.run_report("test,test", [("test", 1, 7), ("test", 1, 6)], [(0, 7), (1, 6), (1, repeat), (1, repeat)])
                self.assert_refused(result, 7, 6)
                self.assertEqual(result.seen, [7, 6])
        result = self.run_report("test,test,test", [("test", 1, 7), ("test", 2, 19), ("test", 1, 6)],
                                 [(0, 7), (1, 19), (2, 6), (2, 6), (2, 6)])
        self.assert_refused(result, 7, 6)
        self.assertEqual(result.seen, [7, 19, 6])

    def test_managed_test_observation_is_also_an_anchor(self):
        result = self.run_report("record", [("record", 2, 19), ("test", 1, 7)],
                                 [(0, 19), (1, 7), (1, 1), (1, 1)], managed=("test", 7))
        self.assert_refused(result, 7, 1)

    def test_different_pcm_and_genuine_repeat_drift_are_allowed(self):
        for clips, audio, replies in (
            ("record", [("record", 2, 19), ("test", 1, 6)], [(0, 19), (1, 6), (1, 6, 0.125)]),
            ("test,test", [("test", 1, 7), ("test", 2, 6)], [(0, 7), (1, 6), (1, 6), (1, 6, 0.125)]),
        ):
            with self.subTest(clips=clips):
                result = self.run_report(clips, audio, replies)
                self.assertIsNone(result.error)
                self.assertEqual(result.opens, [("fixture.cact", "rb"), ("report.json", "w")])
                self.assertEqual(json.loads(result.report)["native_determinism"], {"frames": 6, "max_abs_diff": 0.125})
                self.assertIn("native embed twice: max abs diff 1.250e-01 over 6 frames", result.stdout)


if __name__ == "__main__":
    unittest.main()

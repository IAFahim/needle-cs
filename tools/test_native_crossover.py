import json
import unittest

import numpy as np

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


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
from struct import pack_into
from tempfile import TemporaryDirectory
import unittest
import wave

from golden_whistle import read_wav


class WhistleWavTests(unittest.TestCase):
    def test_complete_pcm_frames_required(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "clip.wav"
            for channels in (1, 2):
                stride = channels * 2
                size = 12 * stride
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((channels, 2, 16000, 0, "NONE", ""))
                    wav.writeframes(b"\x00\x20" * (12 * channels))
                intact = path.read_bytes()
                self.assertEqual(read_wav(path, 4).tolist(), [0.25] * 4)
                for missing in (1, stride):
                    with self.subTest(channels=channels, missing=missing):
                        path.write_bytes(intact[:-missing])
                        with self.assertRaisesRegex(ValueError, "PCM bytes"):
                            read_wav(path, 4)
                for extra in range(1, stride):
                    overdeclared = bytearray(intact)
                    pack_into("<I", overdeclared, 4, len(intact) - 8 + extra + (extra & 1))
                    pack_into("<I", overdeclared, 40, size + extra)
                    for present in (False, True):
                        with self.subTest(channels=channels, extra=extra, present=present):
                            path.write_bytes(overdeclared + b"\0" * (extra + (extra & 1)) if present else overdeclared)
                            with self.assertRaisesRegex(ValueError, "PCM bytes"):
                                read_wav(path, 4)

    def test_unsupported_sample_width_is_always_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "clip.wav"
            for width in (1, 3, 4):
                with self.subTest(width=width):
                    with wave.open(str(path), "wb") as wav:
                        wav.setparams((1, width, 16000, 0, "NONE", ""))
                        wav.writeframes(bytes(12 * width))
                    with self.assertRaisesRegex(ValueError, "sample width"):
                        read_wav(path)


if __name__ == "__main__":
    unittest.main()

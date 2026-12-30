import struct
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from golden_whistle import read_wav


PCM = struct.pack("<hhhhhh", 16384, 0, -16384, 0, 32767, -32767)
EXPECTED = np.array([0.25, -0.25, 0.0], dtype=np.float32)


def chunk(name, payload):
    return name + struct.pack("<I", len(payload)) + payload + b"\0" * (len(payload) & 1)


def wav_bytes(payload, *, width=2, declared=None, leading=b"", trailing=b"", pad_data=False):
    channels, rate = 2, 16000
    frame_bytes = channels * width
    fmt = chunk(b"fmt ", struct.pack("<HHIIHH", 1, channels, rate, rate * frame_bytes,
                                     frame_bytes, width * 8))
    length = len(payload) if declared is None else declared
    riff_size = 4 + len(leading) + len(fmt) + 8 + length + (length & 1) + len(trailing)
    padding = b"\0" if pad_data and (length & 1) else b""
    return (b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
            + leading + fmt + b"data" + struct.pack("<I", length) + payload
            + padding + trailing)


class GoldenWhistleWavTests(unittest.TestCase):
    def read_fixture(self, data, limit=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.wav"
            path.write_bytes(data)
            return read_wav(path, limit)

    def test_valid_stereo_fixture_and_limit(self):
        pcm = self.read_fixture(wav_bytes(PCM))
        np.testing.assert_array_equal(pcm, EXPECTED)
        self.assertEqual(pcm.dtype, np.float32)
        self.assertTrue(pcm.flags.c_contiguous)
        np.testing.assert_array_equal(self.read_fixture(wav_bytes(PCM), 1), EXPECTED[:1])

    def test_valid_fixture_allows_non_audio_chunks_and_padding(self):
        fixture = wav_bytes(PCM, leading=chunk(b"JUNK", b"abc"),
                            trailing=chunk(b"JUNK", b"xyz"))
        np.testing.assert_array_equal(self.read_fixture(fixture), EXPECTED)

    def test_rejects_data_chunk_exceeding_declared_riff_boundary(self):
        fixture = bytearray(wav_bytes(PCM))
        struct.pack_into("<I", fixture, 4, struct.unpack_from("<I", fixture, 4)[0] - 4)
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(fixture)

    def test_rejects_truncated_complete_frame(self):
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(wav_bytes(PCM[:-4], declared=len(PCM)))

    def test_requested_limit_does_not_hide_truncated_fixture(self):
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(wav_bytes(PCM[:-4], declared=len(PCM)), 1)

    def test_rejects_declared_partial_frame_even_when_missing_tail(self):
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(wav_bytes(PCM, declared=len(PCM) + 1))

    def test_rejects_partial_frame_even_when_tail_and_padding_present(self):
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(wav_bytes(PCM + b"x", declared=len(PCM) + 1, pad_data=True))

    def test_rejects_unsupported_sample_width_even_with_optimized_python(self):
        with self.assertRaises((ValueError, wave.Error)):
            self.read_fixture(wav_bytes(b"\x80" * 8, width=1))


if __name__ == "__main__":
    unittest.main()

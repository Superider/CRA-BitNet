"""Offline CPU checks. No model, CUDA device, or network required."""
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert import convert, encode
from run import check_model, COMPRESSED_SHA


class Packing(unittest.TestCase):
    def test_codes(self):
        rng = np.random.default_rng(123)
        patterns = np.array(list(itertools.product(range(3), repeat=5)), dtype=np.uint8)
        for k in (128, 2560, 6912):
            w = rng.integers(0, 3, (243, k), dtype=np.uint8)
            w[:, :5] = patterns
            native = w.reshape(243, -1, 4, 32)
            raw = sum(native[:, :, i] << (6 - 2*i) for i in range(4))
            codes = np.frombuffer(encode(raw.tobytes(), k), dtype=np.uint8).reshape(243, -1)
            self.assertEqual(set(codes[:, 0].tolist()), set(range(243)))
            padded = np.pad(w, ((0, 0), (0, (-k) % 5)), constant_values=1)
            expected = padded.reshape(243, -1, 5) @ (3 ** np.arange(5))
            np.testing.assert_array_equal(codes, expected)

    def test_signed_lookup(self):
        digits = np.array(list(itertools.product([-1, 0, 1], repeat=5)))
        idx = (digits+1) @ (3 ** np.arange(5))
        x = np.random.default_rng(123).integers(-128, 128, (64, 5))
        x = np.vstack([x, np.zeros(5, dtype=int), np.full(5, -128), np.full(5, 127)])
        for valid in range(1, 6):
            a = x.copy()
            a[:, valid:] = 0
            pattern = np.arange(122)
            lut = np.zeros((len(a), 122), dtype=np.int16)
            for j in range(5):
                lut += a[:, [j]] * (pattern % 3 - 1)
                pattern //= 3
            result = lut[:, np.minimum(idx, 242-idx)] * np.where(idx > 121, -1, 1)
            np.testing.assert_array_equal(result, a @ digits.T)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            encode(bytes([255])*32, 128)
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/"bad.gguf", Path(tmp)/"test.cra5"
            src.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                convert(src, dest)
            self.assertFalse(dest.exists())
            with self.assertRaises(SystemExit):
                check_model(src, COMPRESSED_SHA)


if __name__ == "__main__":
    unittest.main()

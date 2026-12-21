import unittest

import numpy as np

from tiles import Layout, Overlay


class Tiles(unittest.TestCase):
    def test_overlay(self):
        for k in (2560, 6912):
            for kind, zero in (("I2_S", 85), ("CRA5", 121)):
                layout = Layout(kind, 32, k)
                base = bytes([zero]) * (32 * layout.stride)
                tile = Overlay(layout, base)
                for start in (32, k - 32):
                    for r in range(32):
                        for c in range(start, start+32):
                            tile.write(r, c, 1 if c % 2 else -1)
                    raw = bytearray(base)
                    for i, b in tile.changes.items():
                        raw[i] = b
                    packed = np.frombuffer(raw, np.uint8).reshape(32, -1)
                    if kind == "I2_S":
                        planes = packed.reshape(32, -1, 1, 32)
                        restored = ((planes >> np.array([6, 4, 2, 0])[None, None, :, None]) & 3)
                    else:
                        restored = (packed[:, :, None] // (3 ** np.arange(5))) % 3
                    actual = restored.reshape(32, -1).astype(int) - 1
                    expected = np.zeros_like(actual)
                    expected[:, start:start+32] = [-1, 1] * 16
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(tile.read(31, start), -1)
                    for c in range(start, start + 32):
                        tile.write(31, c, 0)
                    self.assertTrue(all(i < 31 * layout.stride for i in tile.changes))
                    tile.reset()
                    self.assertFalse(tile.changes)
                with self.assertRaises(IndexError):
                    tile.write(0, k, 1)
                with self.assertRaises(ValueError):
                    tile.write(0, 0, 2)


if __name__ == "__main__":
    unittest.main()

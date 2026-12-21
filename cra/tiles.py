"""Offline reference for sparse, reversible edits to one projection's packed payload."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    kind: str
    rows: int
    k: int

    def __post_init__(self):
        if self.kind not in ("CRA5", "I2_S") or self.k not in (2560, 6912) or self.rows <= 0:
            raise ValueError("Unsupported projection")

    @property
    def stride(self):
        return (self.k + 4) // 5 if self.kind == "CRA5" else self.k // 4

    def address(self, row, col):
        if not (0 <= row < self.rows and 0 <= col < self.k):
            raise IndexError((row, col))
        start = row * self.stride
        if self.kind == "CRA5":
            return start + col // 5, 3 ** (col % 5), 3
        return start + (col // 128) * 32 + col % 32, 4 ** (3 - (col % 128) // 32), 4


class Overlay:
    def __init__(self, layout, payload):
        if not isinstance(payload, bytes) or len(payload) != layout.rows * layout.stride:
            raise ValueError("Expected immutable matrix bytes without the scale trailer")
        self.layout, self.base, self.changes = layout, payload, {}

    def _entry(self, row, col):
        idx, place, radix = self.layout.address(row, col)
        byte = self.changes.get(idx, self.base[idx])
        digit = (byte // place) % radix
        if digit == 3 or (radix == 3 and byte > 242):
            raise ValueError("Invalid weight code")
        return idx, place, byte, digit - 1

    def read(self, row, col):
        return self._entry(row, col)[3]

    def write(self, row, col, weight):
        if type(weight) is not int or weight not in (-1, 0, 1):
            raise ValueError("Expected a signed ternary weight")
        idx, place, byte, old = self._entry(row, col)
        updated = byte + (weight - old) * place
        if updated == self.base[idx]:
            self.changes.pop(idx, None)
        else:
            self.changes[idx] = updated

    def reset(self):
        self.changes.clear()

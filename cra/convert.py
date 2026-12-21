"""Convert the single supported Microsoft checkpoint to experimental CRA5 v2."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

SOURCE_SHA = "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"
I2S, CRA5 = 36, 43
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def number(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def skip(f, kind, count=1):
    if kind == 8:
        for _ in range(count):
            f.seek(number(f, "Q"), 1)
    elif kind == 9:
        skip(f, number(f, "I"), number(f, "Q"))
    else:
        f.seek(count * SCALAR[kind], 1)


def directory(f):
    magic, version, n, metadata = struct.unpack("<4sIQQ", f.read(24))
    if magic != b"GGUF" or version != 3:
        raise ValueError("Expected GGUF v3")
    for _ in range(metadata):
        skip(f, 8)
        skip(f, number(f, "I"))
    entries = []
    for _ in range(n):
        skip(f, 8)
        dims = tuple(number(f, "Q") for _ in range(number(f, "I")))
        pos = f.tell()
        kind, offset = struct.unpack("<IQ", f.read(12))
        entries.append((pos, kind, offset, dims))
    start = (f.tell() + 31) & ~31
    f.seek(0)
    return bytearray(f.read(start)), entries


def encode(raw, k):
    # Native I2_S interleaves four planes of 32 weights in each 128-column group.
    slab = np.frombuffer(raw, dtype=np.uint8).reshape(-1, k // 128, 32)
    digits = np.ones((len(slab), 5 * ((k + 4) // 5)), dtype=np.uint8)
    plane = digits[:, :k].reshape(len(slab), -1, 4, 32)
    for i in range(4):
        plane[:, :, i, :] = (slab >> (6 - 2 * i)) & 3
    if digits.max() > 2:
        raise ValueError("Reserved I2_S code")
    parts = digits.reshape(len(slab), -1, 5)
    code = parts[:, :, 4].copy()
    for i in (3, 2, 1, 0):
        code *= 3
        code += parts[:, :, i]
    payload = code.tobytes()
    # Offline verification only. Restore every byte including the original plane order.
    for i in range(5):
        parts[:, :, i] = code % 3
        code //= 3
    back = np.zeros_like(slab)
    for i in range(4):
        back |= plane[:, :, i, :] << (6 - 2 * i)
    if not np.array_equal(back, slab):
        raise ValueError("Round-trip mismatch")
    return payload


def convert(src, dest):
    if sha(src) != SOURCE_SHA:
        raise ValueError("Unexpected SHA-256. Use Microsoft's ggml-model-i2_s.gguf from the README.")
    if dest.suffix != ".cra5" or dest.exists():
        raise ValueError("Choose a new .cra5 output path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".cra5.partial")
    count = weights = codes = 0
    with src.open("rb") as f, tmp.open("xb") as out:
        hdr, entries = directory(f)
        hdr = hdr.replace(b"bitnet2b", b"cra5v002")
        out.write(hdr)
        for pos, kind, offset, dims in entries:
            f.seek(len(hdr) + offset)
            struct.pack_into("<IQ", hdr, pos, CRA5 if kind == I2S else kind, out.tell() - len(hdr))
            if kind == I2S:
                k, m = dims
                if k not in (2560, 6912) or m % 32:
                    raise ValueError("Unsupported projection shape")
                for row in range(0, m, 256):
                    raw = f.read(min(256, m - row) * k // 4)
                    out.write(encode(raw, k))
                out.write(f.read(32))
                count += 1
                weights += m * k
                codes += m * ((k + 4) // 5)
            else:
                left = int(np.prod(dims)) * {0: 4, 1: 2}[kind]
                while left:
                    block = f.read(min(left, 1 << 22))
                    if not block:
                        raise EOFError("Incomplete tensor")
                    out.write(block)
                    left -= len(block)
            out.write(bytes(-out.tell() % 32))
        if count != 210 or out.tell() != 1083645120:
            raise ValueError("Unexpected model dimensions")
        out.seek(0)
        out.write(hdr)
    tmp.rename(dest)
    return dict(original=src.stat().st_size, encoded=dest.stat().st_size, source_sha256=SOURCE_SHA,
                compressed_sha256=sha(dest), verified=count, weights=weights, payload=weights // 4, codes=codes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path("build-cra/bitnet.cra5"))
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output), indent=2))

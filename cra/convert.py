"""Convert a verified compatible BitNet I2_S checkpoint to CRA5 v2."""
import argparse
import hashlib
import math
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


def directory(f, info=None):
    magic, version, n, metadata = struct.unpack("<4sIQQ", f.read(24))
    if magic != b"GGUF" or version != 3:
        raise ValueError("Expected GGUF v3")
    for _ in range(metadata):
        key = f.read(number(f, "Q")).decode()
        kind = number(f, "I")
        if info is not None and key in ("general.architecture", "general.name", "tokenizer.ggml.pre",
                                        "tokenizer.ggml.model") and kind == 8:
            pos = f.tell()
            info[key] = f.read(number(f, "Q")).decode()
            if key == "general.name":
                info["span"] = (pos, f.tell())
        elif key == "general.alignment":
            if kind != 4 or number(f, "I") != 32:
                raise ValueError("Only 32-byte GGUF alignment is supported")
        else:
            skip(f, kind)
    entries = []
    for _ in range(n):
        name = f.read(number(f, "Q")).decode()
        nd = number(f, "I")
        if not 1 <= nd <= 4:
            raise ValueError("Invalid tensor rank")
        dims = tuple(number(f, "Q") for _ in range(nd))
        pos = f.tell()
        kind, offset = struct.unpack("<IQ", f.read(12))
        entries.append((pos, kind, offset, dims))
        if info is not None:
            info.setdefault("names", []).append(name)
    if info is not None:
        info["end"] = f.tell()
    start = (f.tell() + 31) & ~31
    f.seek(0)
    return bytearray(f.read(start)), entries


def validate_layout(info, entries, payload_size, packed):
    if info.get("general.architecture") not in ("bitnet", "bitnet-b1.58") or "span" not in info:
        raise ValueError("Expected a named BitNet GGUF")
    if packed and info["general.name"] != "cra5v002":
        raise ValueError("Missing CRA5 v2 marker")
    spans, count = [], 0
    for name, (_, kind, offset, dims) in zip(info["names"], entries):
        if not all(dims) or offset % 32:
            raise ValueError(f"Invalid shape or alignment for {name}")
        if kind == (CRA5 if packed else I2S):
            if len(dims) != 2 or not name.startswith("blk.") or not name.endswith(".weight"):
                raise ValueError(f"Unsupported ternary tensor {name}")
            k, m = dims
            size = ((k+4)//5)*m
            if k % 128 or k > (2**31-1)//128 or size % 4 or size >= 2**31:
                raise ValueError(f"Incompatible I2_S shape {dims}")
            length = (size if packed else k*m//4) + 32
            count += 1
        elif kind in (0, 1):
            length = math.prod(dims) * (4 if kind == 0 else 2)
        else:
            raise ValueError(f"Unsupported tensor type {kind} in {name}")
        spans.append((offset, offset+length))
    spans.sort()
    if not count or spans[-1][1] > payload_size or any(b>c for (_, b), (c, _) in zip(spans,spans[1:])):
        raise ValueError("Missing projections, truncated or overlapping payloads")
    return count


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


def convert(src, dest, expected=SOURCE_SHA):
    digest = sha(src)
    if digest != expected.lower():
        raise ValueError("Unexpected SHA-256. Verify the source checkpoint and I2_S format.")
    if dest.suffix != ".cra5" or dest.exists():
        raise ValueError("Choose a new .cra5 output path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".cra5.partial")
    weights = codes = 0
    with src.open("rb") as f:
        info = {}
        hdr, entries = directory(f, info)
        count = validate_layout(info, entries, src.stat().st_size-len(hdr), False)
        begin, end = info["span"]
        header_size = (info["end"] + 16 - (end-begin) + 31) & ~31
        with tmp.open("xb") as out:
            out.write(bytes(header_size))
            for pos, kind, offset, dims in entries:
                f.seek(len(hdr)+offset)
                struct.pack_into("<IQ", hdr, pos, CRA5 if kind == I2S else kind, out.tell()-header_size)
                if kind == I2S:
                    k, m = dims
                    batch = min(256, max(1, (1 << 23)//k))
                    for row in range(0, m, batch):
                        raw = f.read(min(batch, m-row)*k//4)
                        out.write(encode(raw, k))
                    trailer = f.read(32)
                    if len(trailer) != 32 or not math.isfinite(struct.unpack_from("<f", trailer)[0]):
                        raise ValueError("Missing or invalid tensor scale")
                    out.write(trailer)
                    weights += m*k
                    codes += m*((k+4)//5)
                else:
                    left = math.prod(dims) * (4 if kind == 0 else 2)
                    while left:
                        block = f.read(min(left, 1 << 22))
                        if not block:
                            raise EOFError("Incomplete tensor")
                        out.write(block)
                        left -= len(block)
                out.write(bytes(-out.tell() % 32))
            out.seek(0)
            out.write(hdr[:begin]+struct.pack("<Q8s", 8, b"cra5v002")+hdr[end:info["end"]])
    tmp.rename(dest)
    return dict(original=src.stat().st_size, encoded=dest.stat().st_size, source_sha256=digest,
                compressed_sha256=sha(dest), verified=count, weights=weights, payload=weights//4, codes=codes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path("build-cra/bitnet.cra5"))
    parser.add_argument("--source-sha256", default=SOURCE_SHA, help="Expected hash of a trusted compatible I2_S GGUF")
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output, args.source_sha256), indent=2))

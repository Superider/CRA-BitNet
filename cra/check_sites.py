"""Compare the four candidate projection sites with the callback off and on."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from run import BUILD, DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model, executable, environment

WIDTH = dict(attn_sub_norm=2560, attn_out=2560, ffn_norm=2560, ffn_up=6912,
             ffn_gate=6912, ffn_sub_norm=6912, ffn_down=2560)


def trace(path):
    records = {}
    with path.open("rb") as f:
        while header := f.readline():
            name, rows, width = header.decode().split()
            site, layer = name.rsplit("-", 1)
            if int(width) != WIDTH[site] or int(rows) < 1:
                raise ValueError(header)
            vec = np.fromfile(f, dtype="<f4", count=int(width))
            if len(vec) != int(width) or not np.isfinite(vec).all():
                raise ValueError(header)
            key = (site, int(layer))
            records.setdefault(key, []).append((int(rows), vec))
    # Four prefill chunks and one decode, then one repetition.
    for site in WIDTH:
        for layer in range(30):
            seq = records.get((site, layer), [])
            if len(seq) != 10 or [r for r, _ in seq][4::5] != [1, 1]:
                raise ValueError((site, layer, [r for r, _ in seq]))
    if len(records) != 210:
        raise ValueError("Unexpected sites")
    return records


def compare(a, b):
    total = 0
    for key, seq in a.items():
        for (n, x), (m, y) in zip(seq, b[key], strict=True):
            if n != m or not np.array_equal(x, y):
                raise ValueError((key, n, m, float(np.max(np.abs(x-y)))))
            total += x.size
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    check_model(args.source, SOURCE_SHA)
    check_model(DEFAULT, COMPRESSED_SHA)
    ref = first = None
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for name, model in [("I2_S", args.source), ("CRA5", DEFAULT)]:
            for mode in ("bench", "observe"):
                out, vec = Path(tmp)/"logits", Path(tmp)/"vectors"
                cmd = [executable(), mode, model, "1", "1", out]
                if mode == "observe":
                    cmd.append(vec)
                r = subprocess.run(cmd, capture_output=True, env=environment(args.gpu, longer=True))
                if r.returncode or b"offloaded 31/31" not in r.stderr:
                    raise RuntimeError(r.stderr[-1200:])
                x = np.fromfile(out, dtype="<f4")
                if ref is None:
                    ref = x
                if x.size != 256512 or not np.isfinite(x).all() or not np.array_equal(x, ref):
                    raise ValueError((name, mode, x.size, float(np.max(np.abs(x-ref)))))
                print(name, mode, "logits match", flush=True)
                if mode == "observe":
                    data = trace(vec)
                    if first is None:
                        first = data
                    else:
                        total = compare(first, data)
    print(json.dumps(dict(layers=30, sites=WIDTH, values_compared=total, logits_per_run=ref.size,
                          max_difference=0, gpu=args.gpu), indent=2))


if __name__ == "__main__":
    main()

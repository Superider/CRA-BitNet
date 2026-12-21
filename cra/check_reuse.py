"""Verify graph-local table sharing independently of timed trials (Pascal serial path)."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from run import BUILD, DEFAULT, COMPRESSED_SHA, check_model, executable, environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    check_model(DEFAULT, COMPRESSED_SHA)
    ref = None
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for mask, full in [(0, False), (1, False), (2, False), (3, False), (3, True)]:
            env = environment(args.gpu, full=full, longer=True)
            env.update(CRA_REUSE=str(mask), CRA_STATS="1")
            out = Path(tmp) / f"{mask}-{full}.bin"
            cmd = [executable(), "bench", DEFAULT, "2", "1", out]
            r = subprocess.run(cmd, env=env, capture_output=True)
            if r.returncode or b"offloaded 31/31" not in r.stderr:
                raise RuntimeError(r.stderr[-1200:])
            x = np.fromfile(out, dtype="<f4")
            if ref is None:
                ref = x
            if x.size != 3 * 128256 or not np.isfinite(x).all() or not np.array_equal(ref, x):
                raise ValueError("Logit comparison failed")
            lines = re.findall(rb"CRA_STATS ffn=(\d+)/(\d+) qkv=(\d+)/(\d+)", r.stderr)
            expected = (30, 60) if mask & 1 else (0, 0)
            expected += (60, 90) if mask & 2 else (0, 0)
            # Four prompt chunks plus two decode steps, repeated twice.
            target = [expected] * 12 if mask and not full else []
            if [tuple(map(int, entry)) for entry in lines] != target:
                raise ValueError((mask, full, lines))
            print(f"mask={mask} full={full} passes={len(lines)} exact", flush=True)


if __name__ == "__main__":
    main()

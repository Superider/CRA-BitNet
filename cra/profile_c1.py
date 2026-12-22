"""Capture an unprofiled CRA5 control and a separate CUDA-only trace."""
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from profile_reuse import summarize
from run import BUILD, DEFAULT, COMPRESSED_SHA, check_model, executable, environment, sha


def main(nsys, run):
    check_model(DEFAULT, COMPRESSED_SHA)
    folder = BUILD / run
    folder.mkdir()
    env = environment(1, longer=True, reuse=3, tile=8)
    env["PATH"] = str(Path(os.environ["CUDA_PATH"])/"bin") + os.pathsep + env["PATH"]
    result = dict(model=COMPRESSED_SHA, binary=sha(executable()),
                  device=subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=name,driver_version",
                                                  "--format=csv,noheader"], text=True).strip())
    for mode, rounds in [("clean", 5), ("trace", 1)]:
        cmd = [executable(), "bench", DEFAULT, "8", str(rounds), folder/(mode+".bin")]
        if mode == "trace":
            cmd = [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   "--export=sqlite", "-o", folder/"gpu"] + cmd
        p = subprocess.run(cmd, capture_output=True, env=env)
        for stream in ("stdout", "stderr"):
            (folder/(mode+"."+stream)).write_bytes(getattr(p, stream))
        p.check_returncode()
        rows = [s.split(",") for s in p.stdout.decode(errors="replace").splitlines()
                if re.match(r"^\d+,0,128,", s)]
        assert len(rows)==rounds and all(len(r[5].split())==9 for r in rows)
        result[mode] = rows
        print(mode, [r[4] for r in rows], flush=True)
    assert sha(folder/"trace.bin") == sha(folder/"clean.bin")
    assert (folder/"trace.bin").stat().st_size == 9*128256*4
    result["kernels"] = summarize(folder/"gpu.sqlite", 3)
    assert result["kernels"]["decode"]["cra_dot"]["calls"] == 1680
    result["ms"] = statistics.mean(float(r[4]) for r in result["clean"])
    result["tps"] = 1000/result["ms"]
    with (folder/"profile.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["kernels"], result["tps"])


if __name__ == "__main__":
    main(*sys.argv[1:])

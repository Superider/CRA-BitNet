"""Compare I2_S and CRA5 with identical prompts, launch settings and executable."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import numpy as np

from run import BUILD, DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model, executable, environment


def measure(args, folder, mode, reuse=0, tile=0, prefix=0, text=None, adapter=None):
    original = mode.startswith("original")
    env = environment(args.gpu, full=mode == "full", longer=args.long, reuse=reuse, tile=tile)
    path = args.source if original else args.model
    dump = folder / "logits.bin"
    cmd = [executable(), "bench", path, str(args.steps), str(args.rounds), dump]
    if prefix:
        cmd[1] = "validate"
        cmd.append(str(prefix))
    if adapter:
        cmd.extend(["--adapter", adapter])
    res = subprocess.run(cmd, input=text, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    log = res.stderr.decode(errors="replace")
    if res.returncode or "offloaded 31/31" not in log:
        raise RuntimeError(f"{mode}: failed or missing full CUDA offload\n{log[-2200:]}")
    buffers = dict((k, float(v)) for k, v in re.findall(
        r"CUDA0\s+(model|compute|KV) buffer size\s*=\s*([\d.]+)", log))
    rows = [s.split(",") for s in res.stdout.decode().splitlines() if re.match(r"^\d+,\d+,", s)]
    logits = np.fromfile(dump, dtype="<f4")
    prompts = 1 if args.long else 4
    if (len(rows) != prompts * args.rounds or len(logits) != prompts * (1+args.steps) * 128256
            or not np.isfinite(logits).all()):
        raise RuntimeError("Invalid or incomplete probe output")
    tokens = [[int(i) for i in row[5].split()] for row in rows]
    if any(len(t) != args.steps+1 for t in tokens):
        raise RuntimeError("Incomplete token sequence")
    decode = [float(r[4]) for r in rows]
    pp = [float(r[3]) for r in rows]
    counts = [int(r[2]) for r in rows]
    timings = dict(cuda_mib=buffers, decode_tps=1000/statistics.mean(decode),
                   prefill_tps=1000*sum(counts)/sum(pp), prompt_tokens=counts,
                   ms_per_step=decode, prompt_ms=pp, first_round_ids=tokens[:prompts])
    return timings, logits, np.array(tokens)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Original Microsoft I2_S model")
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--long", action="store_true", help="128-token prompt, alternating run order")
    p.add_argument("--packed8", action="store_true", help="Compare I2_S with eight-token CRA5 and both reuses")
    p.add_argument("--steps", type=int)
    p.add_argument("--rounds", type=int)
    args = p.parse_args()
    if args.steps is None:
        args.steps = 64 if args.long else 16
    if args.rounds is None:
        args.rounds = 1 if args.long else 3
    if not 1 <= args.steps <= 128 or not 1 <= args.rounds <= 50:
        p.error("Use 1-128 steps and 1-50 rounds")
    check_model(args.source, SOURCE_SHA)
    check_model(args.model, COMPRESSED_SHA)
    order = (["original1", "symmetric1", "symmetric2", "original2", "original3", "symmetric3"]
             if args.long else ["original", "full", "symmetric", "original_end"])
    data = dict(steps=args.steps, rounds=args.rounds, gpu=args.gpu, modes={})
    dest = BUILD / ("long.json" if args.long else "short.json")
    if args.packed8:
        if not args.long:
            p.error("--packed8 requires --long")
        order = [s.replace("symmetric", "packed8_") for s in order]
        dest = BUILD / "prompt-paired.json"
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for label in order:
            paired = label.startswith("packed8_")
            r, x, ids = measure(args, Path(tmp), label, reuse=3 if paired else 0, tile=8 if paired else 0)
            if not data["modes"]:
                ref, tokens = x, ids
            delta = np.abs(x-ref)
            r.update(max_logit_delta=float(delta.max()), different_logits=int(np.count_nonzero(delta)),
                     logits=len(x), matched_tokens=int((tokens == ids).sum()), total_tokens=int(ids.size))
            data["modes"][label] = r
            print(f"{label}  prefill {r['prefill_tps']:.2f}  decode {r['decode_tps']:.2f} t/s  "
                  f"max logit difference {delta.max():.8g}  tokens {r['matched_tokens']}/{ids.size}", flush=True)
            dest.write_text(json.dumps(data, indent=2)+"\n")
            if r["matched_tokens"] != ids.size or delta.max() > 1e-5:
                raise RuntimeError(f"Equivalence failure. Inspect {dest}")
    print(dest)


if __name__ == "__main__":
    main()

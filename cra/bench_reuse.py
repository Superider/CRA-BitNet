"""Paired CRA5 table reuse trials. Default is two opposite orders on a code prefix."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np

from bench import measure
from run import BUILD, DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model

NAMES = ["baseline", "ffn", "qkv", "both"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--prompt-tiles", action="store_true", help="Compare CRA-02B layouts with both table reuses on")
    p.add_argument("--short", action="store_true")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--orders", type=int, choices=(1, 2, 4), default=2)
    args = p.parse_args()
    args.long = not args.short
    args.model = DEFAULT
    if not (1 <= args.steps <= 128 and 1 <= args.rounds <= 10):
        p.error("Invalid step or round count")
    check_model(args.source, SOURCE_SHA)
    check_model(DEFAULT, COMPRESSED_SHA)
    orders = [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1), (1, 3, 0, 2)]
    names = NAMES
    widths = [0, -4, 2, 4, 8]
    if args.prompt_tiles:
        names = ["cra02", "strided4", "packed2", "packed4", "packed8"]
        orders = [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 4, 0, 3, 1), (1, 3, 0, 4, 2)]
    prefix = "prompt" if args.prompt_tiles else "reuse"
    dest = BUILD / (prefix + ("-short.json" if args.short else "-long.json"))
    trials = []
    data = dict(gpu=args.gpu, steps=args.steps, rounds=args.rounds, trials=trials)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        ref, logits, tokens = measure(args, Path(tmp), "original")
        data["original"] = ref
        print("I2_S", ref["prefill_tps"], ref["decode_tps"], flush=True)
        for order in orders[:args.orders]:
            for mode in order:
                reuse = 3 if args.prompt_tiles else mode
                tile = widths[mode] if args.prompt_tiles else 0
                r, x, ids = measure(args, Path(tmp), names[mode], reuse=reuse, tile=tile)
                if not np.array_equal(tokens, ids) or not np.array_equal(logits, x):
                    raise RuntimeError((mode, float(np.max(np.abs(logits-x))), (ids != tokens).sum()))
                r.update(mode=names[mode], logits=x.size, decisions=ids.size, max_delta=0)
                trials.append(r)
                print(names[mode], round(r["prefill_tps"], 2), round(r["decode_tps"], 2),
                      "exact", flush=True)
                dest.write_text(json.dumps(data, indent=2)+"\n")
    for name in names:
        rows = [r for r in trials if r["mode"] == name]
        ms = mean(v for r in rows for v in r["ms_per_step"])
        pp = mean(v for r in rows for v in r["prompt_ms"])
        n = mean(v for r in rows for v in r["prompt_tokens"])
        print(f"{name}: pp {1000*n/pp:.2f}, tg {1000/ms:.2f}, total {pp+args.steps*ms:.2f} ms")


if __name__ == "__main__":
    main()

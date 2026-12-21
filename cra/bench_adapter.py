"""Compare the same model with and without a native GGUF LoRA, alternating order."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

from bench import measure
from run import BUILD, DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=Path)
    p.add_argument("--original", type=Path, help="Use the given I2_S checkpoint instead of CRA5")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args()
    if not 1 <= args.steps <= 256:
        p.error("Choose 1-256 steps")
    args.model, args.source = DEFAULT, args.original
    args.long, args.rounds = True, 1
    check_model(args.original or DEFAULT, SOURCE_SHA if args.original else COMPRESSED_SHA)
    mode = "original" if args.original else "packed8"
    trials = []
    data = dict(mode=mode, gpu=args.gpu, steps=args.steps, adapter_sha256=sha(args.adapter), trials=trials)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        for active in [False, True, True, False]:
            result, _, _ = measure(args, Path(tmp), mode, reuse=0 if args.original else 3,
                                   tile=0 if args.original else 8, adapter=args.adapter if active else None)
            result["active"] = active
            trials.append(result)
            print(active, result["prefill_tps"], result["decode_tps"], flush=True)
    for flag in (False, True):
        rows = [r for r in trials if r["active"] == flag]
        if rows[0]["first_round_ids"] != rows[1]["first_round_ids"]:
            raise ValueError("Greedy replay mismatch")
        print("active", flag, "pp", 128000/mean(r["prompt_ms"][0] for r in rows),
              "tg", 1000/mean(r["ms_per_step"][0] for r in rows))
    (BUILD / f"adapter-{mode}.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()

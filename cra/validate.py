"""Extended single-slot validation for the CRA-02B release."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from bench import measure
from run import BUILD, DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model


def cases():
    code = "".join(f"def scale_{i}(x):\n    return (x + {i}) * {i+1}\n\n" for i in range(100))
    notes = "".join(f"Shift {i}. The operator inspected valve {i%13} before restarting pump {i%7}. "
                    f"Pressure settled at {40+i%15} kPa. Record the reading in the shift log.\n"
                    for i in range(90))
    config = "".join(f'[channel_{i}]\nname = "inlet_{i%11}"\naddress = {40000+i}\n'
                     f'enabled = {str(i%3 != 0).lower()}\n\n' for i in range(220))
    return [("python", code, 512, 256), ("notes", notes, 1551, 128), ("config", config, 3968, 128)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--case", choices=[c[0] for c in cases()])
    args = p.parse_args()
    args.long, args.model, args.rounds = True, DEFAULT, 1
    check_model(args.source, SOURCE_SHA)
    check_model(DEFAULT, COMPRESSED_SHA)
    for i, (name, text, prefix, steps) in enumerate(cases()):
        if args.case and args.case != name:
            continue
        args.steps = steps
        order = ["original", "packed8"]
        if i % 2:
            order.reverse()
        data = dict(case=name, gpu=args.gpu, prefix=prefix, steps=steps, order=order, modes={})
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            for mode in order:
                packed = mode == "packed8"
                print(f"{name} {prefix}+{steps} {mode} starting", flush=True)
                r, x, ids = measure(args, Path(tmp), mode, reuse=3 if packed else 0,
                                    tile=8 if packed else 0, prefix=prefix, text=text.encode())
                if r["prompt_tokens"] != [prefix]:
                    raise RuntimeError("Incorrect prompt length")
                if not data["modes"]:
                    ref, tokens = x, ids
                delta = float(np.max(np.abs(ref - x)))
                if delta or not np.array_equal(tokens, ids):
                    raise RuntimeError(f"{name} mismatch, max delta {delta}, different IDs {(tokens != ids).sum()}")
                r["total_ms"] = r["prompt_ms"][0] + steps * r["ms_per_step"][0]
                data["modes"][mode] = r
                print(f"{mode} pp {r['prefill_tps']:.2f} tg {r['decode_tps']:.2f} "
                      f"total {r['total_ms']/1000:.3f}s", flush=True)
            data.update(logits=ref.size, decisions=tokens.size, max_delta=delta)
            (BUILD / f"validation-{name}.json").write_text(json.dumps(data, indent=2)+"\n")
            print(f"{name} exact {ref.size} logits, {tokens.size} greedy choices", flush=True)


if __name__ == "__main__":
    main()

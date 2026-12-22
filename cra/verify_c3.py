"""Verify one trusted compatible I2_S/CRA5 pair on a user-provided UTF-8 prefix."""
import argparse
import json
from pathlib import Path
import sys

from bench_c3 import trial
from run import executable, sha, verified_environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("packed", type=Path)
    p.add_argument("out", type=Path, help="New local evidence directory")
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--prefix", type=int, default=8)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    text = sys.stdin.buffer.read(65537).decode()
    if not text or len(text.encode()) > 65536 or not 1 <= args.steps <= 1024 or not 1 <= args.prefix <= 4096-args.steps:
        p.error("Supply 1-65536 bytes of text, a positive token prefix and 1-1024 steps within the model context")
    exe = executable()
    args.out.mkdir()
    results = []
    for mode in ("i2s","base","tile"):
        original = mode == "i2s"
        file = args.source if original else args.packed
        digest = args.source_sha256 if original else args.model_sha256
        env = verified_environment(file, digest, original, args.gpu, 0 if original else 3,
                                   0 if original else 8, 64 if mode == "tile" else 0)
        result = trial(exe,args.out,args.gpu,mode,file,mode,args.steps,args.prefix,text,False,env)
        results.append(result)
    match = all((t["digest"],t["ids"]) == (results[0]["digest"],results[0]["ids"]) for t in results)
    data = dict(exe=sha(exe),gpu=args.gpu,source=args.source_sha256,packed=args.model_sha256,
                prefix=args.prefix,steps=args.steps,exact=match,trials=results)
    (args.out/"comparison.json").write_text(json.dumps(data,indent=2)+"\n")
    if not match:
        raise SystemExit("Logits or greedy choices differ. Inspect the local evidence.")
    print(f"Exact across three paths for {results[0]['logits']} logits. Check tile eligibility separately.")


if __name__ == "__main__":
    main()

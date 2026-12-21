"""Summarize the CRA kernels in a CUDA-only Nsight Systems SQLite export."""
import argparse
import json
import sqlite3
from pathlib import Path


def summarize(db, mask):
    query = """
        SELECT s.value, k.end - k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS s ON k.shortName = s.id
        WHERE s.value IN ('cra_dot', 'cra_prompt', 'cra_tables', 'quantize_i8_s_kernel')
        ORDER BY k.start
    """
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        rows = list(conn.execute(query))
    result = {}
    # The driver replays the same sequence twice. Skip the correctness warm-up.
    cursor = 0
    for phase, steps in [("warmup", 12), ("prefill", 4), ("decode", 8)]:
        counts, durations = {}, {}
        while counts.get("cra_dot", 0) + counts.get("cra_prompt", 0) < 210 * steps:
            if cursor == len(rows):
                raise ValueError("Missing kernels. Use the documented 128+8 single-round workload.")
            name, ns = rows[cursor]
            cursor += 1
            counts[name] = counts.get(name, 0) + 1
            durations[name] = durations.get(name, 0) + ns
        expected = (210 - (30 if mask & 1 else 0) - (60 if mask & 2 else 0)) * steps
        if counts.get("cra_tables") != expected or counts.get("quantize_i8_s_kernel") != expected:
            raise ValueError(counts)
        if phase != "warmup":
            result[phase] = {name: dict(calls=counts[name], ms=round(ns / 1e6, 4))
                             for name, ns in durations.items()}
    if cursor != len(rows):
        raise ValueError("Unexpected extra projections")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("combined", type=Path)
    p.add_argument("--prompt", action="store_true", help="Both traces use reuse=3. Second uses prompt tiles.")
    args = p.parse_args()
    if args.prompt:
        a, b = summarize(args.baseline, 3), summarize(args.combined, 3)
        if "cra_prompt" in a["prefill"] or "cra_prompt" not in b["prefill"] or "cra_prompt" in b["decode"]:
            raise ValueError("Unexpected prompt kernel routing")
        print(json.dumps(dict(cra02=a, packed8=b), indent=2))
        raise SystemExit(0)
    print(json.dumps(dict(baseline=summarize(args.baseline, 0), both=summarize(args.combined, 3)), indent=2))

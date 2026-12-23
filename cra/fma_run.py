"""Launch one instrumented BitNet history in a new set of evidence files."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import time

from fma_cases import HEADER, QUESTIONS, REVISED, UPDATE, filler, question
from run import ROOT, DEFAULT, COMPRESSED_SHA, SOURCE_SHA, environment, check_model, sha


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def stimulus(kind):
    if kind.endswith("-auto") or kind in ("ports-full","pressure-full"):
        from fma_selection_cases import stimulus3
        return stimulus3(kind)
    mode = kind.split("-")[0]
    revision = mode in ("late","buried")
    cap = 256 if kind=="compact" or kind.endswith("-views") else 4096
    items = REVISED if revision else QUESTIONS
    noise = filler("neutral" if kind=="neutral" else "archive")
    lines = [HEADER.encode().hex(),noise.encode().hex()]
    if revision:
        lines.append(UPDATE.encode().hex())
    lines.append(str(len(items)))
    lines.extend(question(q[2]).encode().hex() for q in items)
    return mode if revision else "focus", cap, ("\n".join(lines)+"\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["native","c3"])
    parser.add_argument("kind", choices=["neutral","archive","compact","buried-auto","late-auto","ports-auto","ports-full","pressure-auto","pressure-full","late-full","late-views","buried-full","buried-views"])
    parser.add_argument("gpu", type=int)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exe", type=Path, default=ROOT/"build-c3/bin/cra-bitnet.exe")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    native = args.engine == "native"
    model = args.source if native else DEFAULT
    if not model:
        parser.error("Specify the original GGUF with --source")
    expected = SOURCE_SHA if native else COMPRESSED_SHA
    check_model(model, expected)
    env = environment(args.gpu, reuse=0 if native else 3, tile=0 if native else 8)
    env["GGML_CUDA_I2S_MODE"] = "2" if native else "3"
    env["CRA_DECODE_TILE"] = "0" if native else "64"
    env.pop("CRA_EMBEDDED_TOKENIZER", None)
    mode, cap, payload = stimulus(args.kind)
    args.directory.mkdir(exist_ok=True, parents=True)
    base = args.directory / (args.engine+"-"+args.kind)
    meta = dict(engine=args.engine, kind=args.kind, capacity=cap, steps=8, model_sha256=expected,
                build_sha256=sha(args.exe), gpu=args.gpu, start=stamp(),
                revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                settings={k:env.get(k) for k in ("CUDA_VISIBLE_DEVICES","GGML_CUDA_I2S_MODE",
                          "CRA_REUSE","CRA_PROMPT","CRA_DECODE_TILE","OMP_NUM_THREADS")})
    with base.with_suffix(".input").open("xb") as inp:
        inp.write(payload)
    start = time.perf_counter()
    with base.with_suffix(".stdout").open("xb") as out, base.with_suffix(".stderr").open("xb") as err:
        result = subprocess.run([args.exe,mode,model,"8",str(cap)],env=env,
                                input=payload, stdout=out, stderr=err)
    meta.update(end=stamp(), elapsed_s=round(time.perf_counter()-start,3), status=result.returncode)
    meta["sha256"] = {s:sha(base.with_suffix("."+s)) for s in ("input","stdout","stderr")}
    base.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n",encoding="ascii")
    if result.returncode:
        print(base.with_suffix(".stderr").read_text(errors="replace")[-1500:])
        raise SystemExit(result.returncode)
    print(base.name,meta["elapsed_s"],"s")


if __name__ == "__main__":
    main()

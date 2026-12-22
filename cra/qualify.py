"""Run the frozen TRA-Q100 questionnaire. Keep each run immutable."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

from run import DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model, environment, executable, sha

ROOT = Path(__file__).parent / "qualification"
MODES = {"native": (0,0,0), "cra5": (0,0,0), "reuse": (3,0,0), "prompt8": (3,8,0), "decode64": (3,8,64)}


def questions():
    text = (ROOT/"questions.csv").read_text(encoding="ascii")
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == len({r["id"] for r in rows}) == 100
    return hashlib.sha256(text.encode()).hexdigest(), rows


def run(args):
    version, rows = questions()
    original = args.mode == "native"
    model = args.source if original else args.packed
    if model is None:
        raise ValueError("Pass --source for the native run")
    digest = SOURCE_SHA if original else COMPRESSED_SHA
    check_model(model,digest)
    reuse, prompt, decode = MODES[args.mode]
    env = environment(args.gpu,reuse=reuse,tile=prompt)
    env.pop("CRA_EMBEDDED_TOKENIZER",None)
    env["CRA_DECODE_TILE"] = str(decode)
    if original:
        env["GGML_CUDA_I2S_MODE"] = "2"
    exe = args.exe or executable()
    args.out.mkdir(parents=True)
    data = dict(mode=args.mode,model=digest,exe=sha(exe),questions=version,gpu=args.gpu,
                settings={k:v for k,v in env.items() if k in ("GGML_CUDA_I2S_MODE","CRA_REUSE","CRA_PROMPT","CRA_DECODE_TILE")},
                revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    (args.out/"run.json").write_text(json.dumps(data,indent=2)+"\n")
    with (args.out/"engine.log").open("xb") as log, (args.out/"answers.jsonl").open("x") as out:
        with subprocess.Popen([exe,"qualify",model,"32"],env=env,stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,stderr=log) as p:
            try:
                for i,r in enumerate(rows,1):
                    p.stdin.write((r["question"]+"\n").encode("ascii"))
                    p.stdin.flush()
                    line = p.stdout.readline().decode().strip().split()
                    if len(line)<2 or line[0]!="IDS":
                        raise RuntimeError(f"Missing output for {r['id']}. See engine.log")
                    pieces = [pair.split(":") for pair in line[1:]]
                    raw = bytes.fromhex("".join(b for _,b in pieces))
                    answer = re.split(r"[\r\n]|(?<=\.)[ \t]",raw.decode("utf-8","replace").strip(),1)[0]
                    item = dict(id=r["id"],answer=answer,ids=[int(t) for t,_ in pieces],hex=raw.hex())
                    out.write(json.dumps(item)+"\n")
                    out.flush()
                    if i%10==0:
                        print(args.mode,i,flush=True)
            finally:
                p.stdin.close()
            if p.wait():
                raise RuntimeError("Driver failed")
    log = (args.out/"engine.log").read_bytes()
    offload = re.search(rb"offloaded (\d+)/(\d+) layers",log)
    if not offload or offload[1]!=offload[2] or int(offload[1])==0:
        raise RuntimeError("Check CUDA placement")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=MODES)
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--packed",type=Path,default=DEFAULT)
    p.add_argument("--exe",type=Path)
    p.add_argument("--gpu",type=int,default=1)
    run(p.parse_args())

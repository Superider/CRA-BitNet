"""Run the preselected FMA-04 controller through cold BitNet inference."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from run import DEFAULT, SOURCE_SHA, COMPRESSED_SHA, environment, check_model, sha, ROOT
from fma04_data import encode, EXE
from fma_selection_cases import REVISED, ITEMS, question
from qualify import questions


def prepare(root,exe,model,content=False):
    check_model(model,SOURCE_SHA)
    hist = json.loads((ROOT/"cra/results/fma03-01/positions.json").read_text())["histories"]
    held = [r for r in map(json.loads,(root/"episodes.jsonl").read_text().splitlines()) if r["split"]=="held"]
    tasks = [dict(case="held",name=str(r["id"]),h=r["h"],q=r["q"],y=r["y"],role=r["role"],steps=1)
             for r in held]
    if content:
        old = ROOT/"cra/results/fma04-02/held.jsonl"
        held = list(map(json.loads,old.read_text().splitlines()))
        texts = [r["history"].replace(" = "," value = ") for r in held]
        _,shifted = encode(exe,model,texts,root/"shift.log")
        for tag,history in [("original",[r["h"] for r in held]),("shifted",shifted)]:
            for r,h in zip(held,history,strict=True):
                if r["y"] not in h:
                    raise ValueError("Missing historical target")
                tasks.append(dict(case=tag,name=str(r["id"]),h=h,q=r["q"],y=r["y"],role=r["role"],steps=1))
    strings,extra = [],[]
    for case in ("buried","late","ports","pressure"):
        for name,role,prompt,target,_ in (REVISED if case in ("buried","late") else ITEMS):
            strings.append("Human: "+question(prompt))
            extra.append(dict(case=case,name=name,h=hist[case],y=target,role=role,steps=8))
    for i,item in enumerate(questions()[1]):
        strings.append("Human: "+item["question"]+" Give only the short answer.\n\nBITNETAssistant:")
        extra.append(dict(case="control",name=item["id"],h=held[i%len(held)]["h"],
                          role=item["domain"],steps=1))
    _,ids = encode(exe,model,strings,root/"queries.log")
    for row,q in zip(extra,ids,strict=True):
        tasks.append(dict(row,q=q))
    with (root/"tasks.jsonl").open("x") as out:
        for r in tasks:
            out.write(json.dumps(r)+"\n")


def payload(root,gpu):
    tasks = list(map(json.loads,(root/"tasks.jsonl").read_text().splitlines()))
    part = [r for i,r in enumerate(tasks) if i%2==gpu]
    text = "".join(" ".join(map(str,[len(r["h"]),len(r["q"]),r["steps"],*r["h"],*r["q"]]))+"\n"
                   for r in part)
    return part,text.encode("ascii")


def run(args):
    root = args.root
    content = getattr(args,"content",False)
    if args.engine=="prepare":
        return prepare(root,args.exe,args.model,content)
    native = args.engine=="native"
    model = args.model if native else DEFAULT
    digest = SOURCE_SHA if native else COMPRESSED_SHA
    check_model(model,digest)
    meta = json.loads((root/"data.json").read_text())
    check_model(root/"basis.bin",meta["basis"])
    train = json.loads((root/"41/train.json").read_text())
    check_model(root/"41/trained.bin",train["sha256"])
    if not native:
        for i in range(2):
            prev = json.loads((root/f"native{i}.json").read_text())
            if prev["status"] or prev["exe"]!=sha(args.exe):
                raise ValueError("Complete both original shards on same build first")
    tasks,raw = payload(root,args.gpu)
    env = environment(args.gpu,reuse=0 if native else 3,tile=0 if native else 8)
    env.pop("CRA_EMBEDDED_TOKENIZER",None)
    env["GGML_CUDA_I2S_MODE"]="2" if native else "3"
    env["CRA_DECODE_TILE"]="0" if native else "64"
    base = root/(args.engine+str(args.gpu))
    with base.with_suffix(".input").open("xb") as f:
        f.write(raw)
    start = time.perf_counter()
    cmd = [args.exe,"fast05" if content else "fast04",model,"1",root/"basis.bin",root/"41/initial.bin",root/"41/trained.bin"]
    with base.with_suffix(".stdout").open("xb") as out,base.with_suffix(".stderr").open("xb") as err:
        result = subprocess.run(cmd,env=env,input=raw,stdout=out,stderr=err)
    summary = dict(command=cmd[1],engine=args.engine,gpu=args.gpu,model=digest,exe=sha(args.exe),tasks=len(tasks),
                   seconds=time.perf_counter()-start,status=result.returncode,
                   revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                   settings={k:env.get(k) for k in ("GGML_CUDA_I2S_MODE","CRA_PROMPT","CRA_REUSE","CRA_DECODE_TILE")},
                   sha256={ext:sha(base.with_suffix("."+ext)) for ext in ["input","stderr","stdout"]})
    base.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")
    if result.returncode:
        raise SystemExit(base.with_suffix(".stderr").read_text(errors="replace")[-600:])
    print(base,summary["seconds"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("engine",choices=["prepare","native","c3"])
    p.add_argument("--content",action="store_true",help="FMA-05 content controller and transfer cases")
    p.add_argument("--gpu",type=int,choices=[0,1],default=0)
    p.add_argument("--exe",type=Path,default=EXE)
    run(p.parse_args())

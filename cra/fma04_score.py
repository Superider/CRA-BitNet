"""Verify paired traces and make a portable, small results directory."""
import csv
import json
from pathlib import Path
import re
import shutil
from statistics import mean
import argparse
import zipfile
import hashlib
import numpy as np
from fma04_run import payload, ROOT, SOURCE_SHA, COMPRESSED_SHA, sha
from fma04_train import initial, step, batch, load
from fma_score import write_csv, require

ARMS = ["disabled","initial","trained","clear"]


def parse(line,task,arm):
    tag,number,nearest,ms,*pieces = line.split()
    require(tag=="ANSWER" and ARMS[int(number)]==arm,"Wrong arm")
    ids = [int(s.split(":")[0]) for s in pieces]
    require(1<=len(ids)<=(1 if arm=="clear" else task["steps"]),"Token count")
    raw = "".join(s.split(":")[1] for s in pieces)
    first = re.search(rb"[+-]?[0-9]+",bytes.fromhex(raw))
    pred = ids[0] if task["case"] in ("held","original","shifted") else (int(first[0]) if first else None)
    return dict(case=task["case"],name=task["name"],role=task["role"],arm=arm,
                history=len(task["h"]),query=len(task["q"]),target=task.get("y"),
                pred=pred,correct=pred==task["y"] if "y" in task else None,
                nearest=int(nearest),first=ids[0],ids=" ".join(map(str,ids)),raw=raw,ms=float(ms))


def read(root,content=False):
    runs,answers = {},{}
    ref = json.loads((root/"41/train.json").read_text())
    for engine in ("native","c3"):
        series = []
        for gpu in range(2):
            base = root/(engine+str(gpu))
            run = json.loads(base.with_suffix(".json").read_text())
            require(run["status"]==0 and run["gpu"]==gpu and run["engine"]==engine,"Bad run")
            require(run["model"]==(SOURCE_SHA if engine=="native" else COMPRESSED_SHA),"Wrong weights")
            if content:
                require(run.get("command")=="fast05","Wrong diagnostic")
                require(run["settings"]==dict(GGML_CUDA_I2S_MODE="2" if engine=="native" else "3",
                        CRA_PROMPT=None if engine=="native" else "8",CRA_REUSE=None if engine=="native" else "3",
                        CRA_DECODE_TILE="0" if engine=="native" else "64"),"Wrong settings")
            for ext,digest in run["sha256"].items():
                require(sha(base.with_suffix("."+ext))==digest,"Digest")
            tasks,raw = payload(root,gpu)
            require(base.with_suffix(".input").read_bytes()==raw and len(tasks)==(164 if content else 100),"Changed inputs")
            log = base.with_suffix(".stderr").read_text(errors="replace")
            require("offloaded 31/31" in log and re.search(r"CUDA0 KV buffer size =\s*18.75 MiB",log),"Placement")
            records = iter(base.with_suffix(".stdout").read_text().splitlines())
            for task in tasks:
                group = [parse(next(records),task,arm) for arm in ARMS]
                require(group[0]["first"]==group[-1]["first"],"Reset")
                if task["case"]=="held":
                    for arm in group[1:3]:
                        require(arm["nearest"]==ref[arm["arm"]][int(task["name"])],"NumPy/C++ mismatch")
                series.extend(group)
            require(next(records,None) is None,"Extra cases")
            runs[base.name] = run
        answers[engine] = series
    require(len({v["exe"] for v in runs.values()})==1,"Different binaries")
    same = sum(a["ids"]==b["ids"] and a["raw"]==b["raw"] for a,b in zip(*answers.values(),strict=True))
    return runs,answers,same


def cross(training,validation,x,c,rows):
    held = [r for r in rows if r["split"]=="held"]
    result = []
    for seed in [41,42,43]:
        p = np.fromfile(training/str(seed)/"trained.bin",dtype="<f4")
        pred = (step(p,x,c,batch(held),False)@c.T).argmax(axis=1)
        marks = {role:sum(int(a==r["y"]) for r,a in zip(held,pred) if r["role"]==role)
                 for role in ["overwrite","restore","noise","stable"]}
        result.append(dict(train=training.name,test=validation.name,seed=seed,total=sum(marks.values()),**marks))
    return result


def archive(root,out):
    files = {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.name!="basis.bin"}
    path = root.with_suffix(".zip")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(root/name,name)
    with zipfile.ZipFile(path) as z:
        require(set(files)==set(z.namelist()),"Archive members")
        for name,digest in files.items():
            require(hashlib.sha256(z.read(name)).hexdigest()==digest,name)
    dump(out/"archive.json",dict(name=path.name,sha256=sha(path),files=files))


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="ascii")


def score(root,other,out):
    runs,answers,same = read(root)
    x,c,rows = load(root)
    require(sha(root/"basis.bin")==sha(other/"basis.bin"),"Different codes")
    scores = []
    for engine,series in answers.items():
        disabled = {(r["case"],r["name"]):r for r in series if r["arm"]=="disabled"}
        for case,count in [("held",64),("buried",9),("late",9),("ports",9),("pressure",9),("control",100)]:
            for arm in ARMS[:3]:
                part = [r for r in series if r["case"]==case and r["arm"]==arm]
                require(len(part)==count,"Incomplete")
                scores.append(dict(engine=engine,case=case,arm=arm,n=count,
                          correct=sum(bool(r["correct"]) for r in part) if case!="control" else "",
                          changed=sum(r["first"]!=disabled[case,r["name"]]["first"] for r in part),
                          mean_cpu_ms=round(mean(r["ms"] for r in part),3)))
    out.mkdir(parents=True)
    write_csv(out/"scores.csv",scores)
    write_csv(out/"answers.csv",[dict(engine=engine,**r) for engine,a in answers.items() for r in a])
    write_csv(out/"cross.csv",cross(root,root,x,c,rows)+cross(other,root,x,c,rows))
    dump(out/"evidence.json",dict(runs=runs,paired=same))
    shutil.copyfile(root/"data.json",out/"data.json")
    with (out/"held.jsonl").open("x",newline="\n") as f:
        for r in rows:
            if r["split"]=="held":
                f.write(json.dumps(r)+"\n")
    for seed in [41,42,43]:
        folder = root/str(seed)
        trace = json.loads((folder/"train.json").read_text())
        require(sha(folder/"trained.bin")==trace["sha256"],"Controller hash")
        require((folder/"initial.bin").read_bytes()==initial(seed).tobytes(),"Initialization")
        dump(out/f"seed{seed}.json",trace)
        shutil.copyfile(folder/"trained.bin",out/f"seed{seed}.bin")
    archive(root,out)
    print(root,same,"/800 pairs",len(rows),"examples")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ["root","other","out"]:
        p.add_argument(name,type=Path)
    args = p.parse_args()
    score(args.root,args.other,args.out)

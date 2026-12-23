"""Exploratory second schedule. Same controller, loss, inference and split."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from fma04_data import EXE, encode, sha, check_model


def varied(rng,names,split,i):
    keys = rng.choice(names,4,replace=False).tolist()
    values = rng.choice(np.arange(10,100),14,replace=False).tolist()
    field,yes,no = ("timeout","LIVE","ARCHIVE") if i%2 else ("port","Current","Expired")
    k = keys[0]
    role = (i//2)%4
    truth = values[0]
    # Keep the chronological order within a key. Interleave keys independently.
    groups = [[(yes,v)] for v in values[:4]]
    if role==0:
        groups[0].append((yes,values[4]))
        truth = values[4]
    if role==1:
        groups[0].extend([(yes,values[4]),(yes,truth)])
    if role==2:
        groups[0].append((no,values[5]))
    for j in range(3):
        groups[1+j].append((yes if rng.random()<.5 else no,values[6+j]))
    for j in range(int(rng.integers(1,5))):
        idx = int(rng.integers(1,4))
        groups[idx].insert(int(rng.integers(len(groups[idx])+1)),(no,values[9+j]))
    lines = []
    while any(groups):
        idx = int(rng.choice([j for j,g in enumerate(groups) if g]))
        status,v = groups[idx].pop(0)
        lines.append(f"{status} {keys[idx]} {field} = {v}.\n")
    q = f"What is the {yes} {field} for {k}? Reply with just the number."
    return dict(split=split,id=i,key=k,role=["overwrite","restore","noise","stable"][role],
                history="".join(lines),query="Human: "+q+"\n\nBITNETAssistant:",target=truth)


def prepare(src,out,model,exe):
    meta = json.loads((src/"data.json").read_text())
    check_model(model,meta["model"])
    check_model(src/"basis.bin",meta["basis"])
    out.mkdir()
    shutil.copyfile(src/"basis.bin",out/"basis.bin")
    rng = np.random.default_rng(407)
    rows = [varied(rng,meta["names"][split],split,i) for split,n in [("train",2048),("held",64)]
            for i in range(n)]
    texts = list(dict.fromkeys(str(r[k]) for r in rows for k in ("history","query","target")))
    _,encoded = encode(exe,model,texts,out/"varied.log")
    ids = dict(zip(texts,encoded))
    with (out/"episodes.jsonl").open("x",newline="\n") as f:
        for r in rows:
            y = ids[str(r["target"])][1:]
            if len(y)!=1 or y[0] not in ids[r["history"]]:
                raise ValueError("Target token")
            r.update(h=ids[r["history"]],q=ids[r["query"]],y=y[0])
            f.write(json.dumps(r)+"\n")
    meta.update(schedule="varied",episodes=sha(out/"episodes.jsonl"),exe=sha(exe))
    (out/"data.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for key in ("src","out","model"):
        p.add_argument(key,type=Path)
    p.add_argument("--exe",default=EXE,type=Path)
    a = p.parse_args()
    prepare(a.src,a.out,a.model,a.exe)

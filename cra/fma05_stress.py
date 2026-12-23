"""Post-training boundary probes. No updates to trained controllers."""
import argparse
import json
from pathlib import Path
import numpy as np
from fma04_data import EXE, encode, check_model, sha
from fma04_score import write_csv,require,dump
from fma05_train import load,batch,step


def rewrite(r,variant):
    lines = []
    q = r["query"]
    for line in r["history"].splitlines():
        status,name,field,*rest = line.split()
        value = rest[-1].rstrip(".")
        if variant=="status":
            alias = dict(Current="Active",LIVE="Active",Expired="Obsolete",ARCHIVE="Obsolete")
            line = line.replace(status,alias[status],1)
            q = q.replace(status,alias[status])
        elif variant=="long":
            line = f"{status} {name} {field} has been assigned the following new configuration number = {value}."
        elif variant=="query":
            q = f"Human: I need the latest {field} setting for {r['key']}. Which number should I use?\n\nBITNETAssistant:"
        elif variant=="reverse":
            line = f"{status} {field} {value} belongs to {name}."
        elif variant!="original":
            raise ValueError(variant)
        lines.append(line)
    return "".join(s+"\n" for s in lines),q


def stress(root,model,exe):
    x,c,rows = load(root)
    meta = json.loads((root/"data.json").read_text())
    check_model(model,meta["model"])
    held = [r for r in rows if r["split"]=="held"]
    groups = {k:[rewrite(r,k) for r in held] for k in ["original","query","status","long","reverse"]}
    strings = list(dict.fromkeys(s for group in groups.values() for pair in group for s in pair))
    _,ids = encode(exe,model,strings,root/"stress.log",gpu=1)
    mapping = dict(zip(strings,ids))
    scores,raw = [],{}
    for k,pairs in groups.items():
        examples = [dict(r,h=mapping[h],q=mapping[q]) for r,(h,q) in zip(held,pairs,strict=True)]
        require(all(r["y"] in r["h"] for r in examples),"Changed token target")
        require(k!="original" or examples==held,"Tokenizer changed")
        raw[k] = {}
        for seed in (41,42,43):
            param = root/str(seed)/"trained.bin"
            require(sha(param)==json.loads((param.parent/"train.json").read_text())["sha256"],"Snapshot")
            w = np.fromfile(param,dtype="<f4")
            pred = (step(w,x,c,batch(examples),False)@c.T).argmax(axis=1).tolist()
            raw[k][seed] = pred
            scores.append(dict(test=k,seed=seed,correct=sum(int(a==r["y"]) for a,r in zip(pred,held)),n=len(pred)))
    dump(root/"stress_ids.json",raw)
    dump(root/"stress_inputs.json",groups)
    write_csv(root/"stress.csv",scores)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--exe",type=Path,default=EXE)
    stress(**vars(p.parse_args()))

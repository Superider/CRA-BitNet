"""Post-training memory-only stress test. Vary surface form, hold facts fixed."""
import argparse
from pathlib import Path
import json
import numpy as np
from fma04_data import EXE, encode, check_model
from fma04_train import load, step, batch
from fma_score import require, write_csv


def stress(root,model,exe):
    x,c,rows = load(root)
    check_model(model,json.loads((root/"data.json").read_text())["model"])
    held = [r for r in rows if r["split"]=="held"]
    variants = {
        "original":held,
        "extra_word":[dict(r,history=r["history"].replace(" = "," value = ")) for r in held],
        "extra_prefix":[dict(r,history="Settings follow.\n"+r["history"]) for r in held],
        "short_question":[dict(r,query=r["query"].replace(" Reply with just the number.","")) for r in held],
    }
    strings = list(dict.fromkeys(r[k] for group in variants.values() for r in group for k in ("history","query")))
    _,ids = encode(exe,model,strings,root/"stress.log",gpu=1)
    tokens = dict(zip(strings,ids))
    scores = []
    with (root/"stress.jsonl").open("x") as f:
        for tag,group in variants.items():
            samples = [dict(r,h=tokens[r["history"]],q=tokens[r["query"]]) for r in group]
            require(all(r["y"] in r["h"] for r in samples),"Changed target token")
            if tag=="original":
                require(samples==held,"Tokenizer drift")
            for seed in [41,42,43]:
                w = np.fromfile(root/str(seed)/"trained.bin",dtype="<f4")
                pred = (step(w,x,c,batch(samples),False)@c.T).argmax(axis=1).tolist()
                n = sum(r["y"]==a for r,a in zip(samples,pred,strict=True))
                scores.append(dict(variant=tag,seed=seed,correct=n,total=len(held)))
                f.write(json.dumps(dict(variant=tag,seed=seed,ids=pred))+"\n")
    write_csv(root/"stress.csv",scores)
    print(scores)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--exe",type=Path,default=EXE)
    stress(**vars(p.parse_args()))

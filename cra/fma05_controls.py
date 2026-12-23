"""Inspect up to eight tokens where a populated controller changed the first."""
import argparse
import json
from pathlib import Path
import subprocess

from fma04_data import EXE, SOURCE_SHA, check_model
from fma04_run import payload
from fma04_score import parse, ARMS, require, write_csv
from run import environment


def inspect(root,model,exe):
    check_model(model,SOURCE_SHA)
    chosen = []
    for i in [0,1]:
        records = iter((root/f"native{i}.stdout").read_text().splitlines())
        for task in payload(root,i)[0]:
            group = [parse(next(records),task,arm) for arm in ARMS]
            if task["case"]=="control" and group[0]["first"]!=group[2]["first"]:
                chosen.append((dict(task,steps=8),group))
    if not chosen:
        return
    inputs = "".join(" ".join(map(str,[len(t["h"]),len(t["q"]),8,*t["h"],*t["q"]]))+"\n"
                     for t,_ in chosen)
    cmd = [exe,"fast05",model,"1",root/"basis.bin",root/"41/initial.bin",root/"41/trained.bin"]
    env = environment(1)
    env.update(GGML_CUDA_I2S_MODE="2",CRA_DECODE_TILE="0")
    env.pop("CRA_EMBEDDED_TOKENIZER",None)
    with (root/"changes.log").open("xb") as log:
        result = subprocess.run(cmd,input=inputs.encode(),env=env,stdout=subprocess.PIPE,stderr=log,check=True)
    (root/"changes.stdout").write_bytes(result.stdout)
    records = iter(result.stdout.decode().splitlines())
    rows = []
    for task,previous in chosen:
        group = [parse(next(records),task,arm) for arm in ARMS]
        require([g["first"] for g in group]==[g["first"] for g in previous],"First token mismatch")
        row = dict(id=task["name"])
        for g in (group[0],group[2]):
            row[g["arm"]] = json.dumps(bytes.fromhex(g["raw"]).decode("utf8","replace"))
        rows.append(row)
    require(next(records,None) is None,"Extra rows")
    write_csv(root/"changes.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--exe",type=Path,default=EXE)
    inspect(**vars(p.parse_args()))

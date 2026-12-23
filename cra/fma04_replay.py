"""Fresh process on a compatible native model, with model-local episodes only."""
import argparse
import json
from pathlib import Path
import subprocess
from fma04_data import EXE, sha, check_model
from fma04_score import parse, ARMS
from fma_score import require, write_csv
from fma04_train import initial, load
from run import verified_environment


def replay(root,model,out,exe,seed,gpu,export,content=False):
    meta = json.loads((root/"data.json").read_text())
    env = verified_environment(model,meta["model"],True,gpu,0,0,0)
    env["GGML_CUDA_I2S_MODE"] = "2"
    _,_,rows = load(root)
    held = [dict(r,case="held",name=str(r["id"]),steps=1) for r in rows if r["split"]=="held"]
    params = root/str(seed)/"trained.bin"
    trace = root/str(seed)/"train.json"
    if export:
        other = json.loads((export/"data.json").read_text())
        require(all(meta[k]==other[k] for k in ("model","basis","episodes")),"Incompatible controller")
        params,trace = export/f"seed{seed}.bin",export/f"seed{seed}.json"
    info = json.loads(trace.read_text())
    check_model(params,info["sha256"])
    require(params.stat().st_size==4*info["parameters"],"Controller size")
    out.mkdir(parents=True)
    make_initial = initial
    if content:
        from fma05_train import initial as make_initial
    make_initial(seed).tofile(out/"initial.bin")
    data = "".join(" ".join(map(str,[len(r["h"]),len(r["q"]),1,*r["h"],*r["q"]]))+"\n" for r in held)
    (out/"input.txt").write_bytes(data.encode())
    cmd = [exe,"fast05" if content else "fast04",model,"1",root/"basis.bin",out/"initial.bin",params]
    with (out/"engine.log").open("xb") as err:
        result = subprocess.run(cmd,input=data.encode(),env=env,stderr=err,stdout=subprocess.PIPE,check=True)
    (out/"output.txt").write_bytes(result.stdout)
    source = iter(result.stdout.decode().splitlines())
    answers = []
    for i,r in enumerate(held):
        group = [parse(next(source),r,arm) for arm in ARMS]
        require(group[3]["first"]==group[0]["first"] and group[2]["nearest"]==info["trained"][i],"Parity")
        answers.extend(group)
    require(len(held)==64 and next(source,None) is None,"Incomplete")
    write_csv(out/"answers.csv",answers)
    scores = {arm:sum(a["correct"] for a in answers if a["arm"]==arm) for arm in ARMS}
    summary = dict(model=meta["model"],basis=meta["basis"],controller=sha(params),seed=seed,
                   exe=sha(exe),gpu=gpu,n=len(held),scores=scores,output=sha(out/"output.txt"))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(scores)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("root","model","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--content",action="store_true",help="FMA-05 controller")
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--gpu",type=int,default=1)
    p.add_argument("--exe",type=Path,default=EXE)
    p.add_argument("--export",type=Path)
    replay(**vars(p.parse_args()))

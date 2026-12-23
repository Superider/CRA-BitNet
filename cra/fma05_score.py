"""Audit, score and archive the frozen FMA-05 comparison."""
import argparse
import json
from pathlib import Path
import shutil
from statistics import mean
import numpy as np
from fma05_train import initial,step,batch,load,BASE,F,L
from fma04_score import read,write_csv,require,sha,dump,archive,ROOT
from fma04_train import step as legacy


CASES = dict(held=64,original=64,shifted=64,buried=9,late=9,ports=9,pressure=9,control=100)


def offline(root,x,c,tasks):
    scores = []
    for case in ("held","original","shifted"):
        part = [r for r in tasks if r["case"]==case]
        data = batch(part)
        for seed in (41,42,43):
            prev = ROOT/"cra/results/fma04-02"/f"seed{seed}.bin"
            current = root/str(seed)/"trained.bin"
            for arm in ("fma04","trained","no_content"):
                weights = np.fromfile(prev if arm=="fma04" else current,dtype="<f4")
                if arm=="no_content":
                    weights[BASE+L:-2*F] = 0
                fn = legacy if arm=="fma04" else step
                ids = (fn(weights,x,c,data,False)@c.T).argmax(1)
                by_role = {role:sum(int(t["y"]==v) for t,v in zip(part,ids) if t["role"]==role)
                           for role in ("overwrite","restore","noise","stable")}
                scores.append(dict(case=case,seed=seed,arm=arm,correct=sum(by_role.values()),**by_role))
    return scores


def score(root,out):
    runs,answers,same = read(root,content=True)
    x,c,rows = load(root)
    tasks = list(map(json.loads,(root/"tasks.jsonl").read_text().splitlines()))
    require(len(set((t["case"],t["name"]) for t in tasks))==len(tasks)==328,"Repeated probes")
    require(sha(root/"basis.bin")==json.loads((ROOT/"cra/results/fma04-02/data.json").read_text())["basis"],
            "Different basis")
    scores = []
    for engine,series in answers.items():
        off = {(r["case"],r["name"]):r for r in series if r["arm"]=="disabled"}
        for case,n in CASES.items():
            for arm in ("disabled","initial","trained"):
                part = [r for r in series if r["case"]==case and r["arm"]==arm]
                require(len(part)==n,"Incomplete")
                scores.append(dict(engine=engine,case=case,arm=arm,n=n,
                              correct=sum(bool(r["correct"]) for r in part) if case!="control" else "",
                              changed=sum(r["first"]!=off[case,r["name"]]["first"] for r in part),
                              mean_cpu_ms=round(mean(r["ms"] for r in part),3)))
    active = {r["case"]:r for r in scores if r["arm"]=="trained" and r["engine"]=="c3"}
    gates = dict(narrow=all(active[k]["correct"]>=58 for k in ("held","original","shifted")),
                 interference=active["control"]["changed"]<10,
                 transfer=all(active[k]["correct"]==9 for k in ("buried","late","ports","pressure")),
                 parity=same==len(answers["native"])==1312)
    out.mkdir(parents=True)
    write_csv(out/"scores.csv",scores)
    write_csv(out/"answers.csv",[dict(engine=e,**r) for e,a in answers.items() for r in a])
    write_csv(out/"offline.csv",offline(root,x,c,tasks))
    dump(out/"evidence.json",dict(runs=runs,paired=same,gates=gates))
    shutil.copyfile(root/"data.json",out/"data.json")
    with (out/"held.jsonl").open("x",newline="\n") as f:
        for r in rows:
            if r["split"]=="held":
                f.write(json.dumps(r)+"\n")
    for seed in (41,42,43):
        folder = root/str(seed)
        trace = json.loads((folder/"train.json").read_text())
        require(sha(folder/"trained.bin")==trace["sha256"],"Weights changed")
        require((folder/"initial.bin").read_bytes()==initial(seed).tobytes(),"Initialization")
        dump(out/f"seed{seed}.json",trace)
        shutil.copyfile(folder/"trained.bin",out/f"seed{seed}.bin")
    print(same,gates)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--archive",action="store_true",help="Archive raw data after scoring and qualification")
    args = p.parse_args()
    if args.archive:
        archive(args.root,args.out)
    else:
        score(args.root,args.out)

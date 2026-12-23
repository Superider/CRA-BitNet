"""Audit FMA-03 histories, selected source positions and paired model output."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from fma_selection_cases import OLD, ITEMS, REVISED, stimulus3
from fma_score import require, evidence, probe, paired, write_csv

ARMS = ["buried-auto","late-auto","ports-full","ports-auto","pressure-full","pressure-auto"]


def validate_pick(indices,size):
    require(0<len(indices)<=192 and indices[0]==0 and indices[-1]<size
            and sorted(set(indices))==indices,"Invalid working state")


def collect(base):
    meta = evidence(base)
    kind = meta["kind"]
    _,cap,raw = stimulus3(kind)
    require(cap==meta["capacity"] and base.with_suffix(".input").read_bytes()==raw,"Input mismatch")
    source = iter(base.with_suffix(".stdout").read_text().splitlines())
    tag,*ids = next(source).split()
    history = list(map(int,ids))
    require(tag=="HISTORY" and 1<len(history)<=4096,"Missing history")
    case,arm = kind.split("-")
    if case in ("buried","late"):
        require(history==json.loads((OLD/"histories.json").read_text())[case],"Changed FMA-02 input")
    items = ITEMS if case in ("ports","pressure") else REVISED
    rows,picks = [],[]
    for i in range(len(items)):
        size = len(history)
        if arm=="auto":
            tag,*positions = next(source).split()
            indices = list(map(int,positions))
            require(tag=="PICK","Missing selection")
            validate_pick(indices,size)
            picks.append(indices)
            size = len(indices)
        row = probe(next(source),meta,items)
        require((row["index"],row["depth"],row["stage"])==(i,size,arm),"Unexpected probe")
        rows.append(row)
    require(next(source,None) is None,"Extra output")
    return meta,history,picks,rows


def score(src,out):
    runs, checks, histories, positions, answers = {},{},{},{},{}
    stats,flat = [],[]
    for engine in ["native","c3"]:
        for arm in ARMS:
            key = engine+"-"+arm
            meta,history,picks,rows = collect(src/key)
            runs[key],answers[key] = meta,rows
            case = arm.split("-")[0]
            require(histories.setdefault(case,history)==history,"Unmatched history")
            require(positions.setdefault(arm,picks)==picks,"Different selections")
            if engine=="c3":
                other = runs["native-"+arm]
                require(other["end"]<=meta["start"] and other["gpu"]==meta["gpu"],"Order or device")
                checks[arm] = paired(answers["native-"+arm],rows)
            flat.extend(rows)
            stats.append(dict(engine=engine,arm=arm,length=len(history),goal=int(rows[0]["correct"]),
                              reads=sum(r["correct"] for r in rows[1:]),
                              min_depth=min(r["depth"] for r in rows),max_depth=max(r["depth"] for r in rows),
                              unique_picks=len(set(map(tuple,picks))),mean_ms=round(mean(r["ms"] for r in rows),2)))
    require(len({m["build_sha256"] for m in runs.values()})==1,"Mixed builds")
    with (OLD/"answers.csv").open(encoding="utf8",newline="") as file:
        controls = list(csv.DictReader(file))
    for case in ("buried","late"):
        for stage in ("full","initial","edges","recent","marked"):
            prior = [r for r in controls if r["engine"]=="c3" and r["kind"].startswith(case+"-")
                     and r["stage"]==stage]
            require(len(prior)==9 and [r["name"] for r in prior]==[q[0] for q in REVISED],"Control mismatch")
            checks[case+"_vs_"+stage] = dict(goal=int(prior[0]["correct"]=="True"),
                                              reads=sum(r["correct"]=="True" for r in prior[1:]))
    passed = all(r["goal"] and r["reads"]==8 for r in stats if r["arm"] in ("buried-auto","late-auto","ports-auto"))
    out.mkdir(parents=True)
    write_csv(out/"scores.csv",stats)
    write_csv(out/"answers.csv",flat)
    (out/"positions.json").write_text(json.dumps(dict(histories=histories,picks=positions))+"\n")
    (out/"evidence.json").write_text(json.dumps(dict(passed=passed,checks=checks,runs=runs),indent=2)+"\n")
    print("All-task gate",passed,"identical sequences",sum(checks[a]["same_ids"] for a in ARMS),"/ 54")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    score(args.src,args.out)

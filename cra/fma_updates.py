"""Verify state construction and measure correction handling in FMA-02."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from fma_cases import REVISED, NAMES, LIVE, CHANGES
from fma_run import stimulus
from fma_score import require, evidence, probe, paired, write_csv

ORIGINAL = dict(zip(NAMES,LIVE))


def inspect_view(rows):
    revised = [r for r in rows if r["name"] in CHANGES]
    stable = [r for r in rows if r["name"] in ORIGINAL and r["name"] not in CHANGES]
    return dict(ticket=int(rows[0]["correct"]), revised=sum(r["correct"] for r in revised),
                stable=sum(r["correct"] for r in stable),
                stale=sum(r["first"]==ORIGINAL[r["name"]] for r in revised),
                archived=sum(r["decoy"] for r in rows), missing=sum(r["first"] is None for r in rows),
                mean_ms=round(mean(r["ms"] for r in rows),2))


def views(history,header,pos,length):
    require(len(history)==1536 and history[:len(header)]==header,"Bad full history")
    require(len(header)<=pos and length>0 and pos+length<=len(history),"Bad update")
    return dict(full=history, initial=header, recent=header[:1]+history[-191:],
                edges=history[:96]+history[-96:], marked=header+history[pos:pos+length])


def collect(base):
    meta = evidence(base)
    mode,cap,data = stimulus(meta["kind"])
    require(meta["capacity"]==cap and data==base.with_suffix(".input").read_bytes(),"Unexpected input")
    source = iter(base.with_suffix(".stdout").read_text().splitlines())
    tag,*header = next(source).split()
    require(tag=="HEADER" and header,"Missing header")
    tag,offset,length = next(source).split()
    require(tag=="UPDATE" and int(offset)==(512 if mode=="buried" else 1536-int(length)),"Offset")
    meta.update(offset=int(offset),length=int(length))
    ids, results = {}, {}
    for name in (["full"] if cap==4096 else ["initial","recent","edges","marked"]):
        tag,stage,*tokens = next(source).split()
        require((tag,stage)==("VIEW",name) and tokens,"State order")
        ids[stage] = list(map(int,tokens))
        if name=="full":
            tag,ms = next(source).split()
            require(tag=="PREFILL" and float(ms)>0,"No prefill time")
            meta["prefill_ms"] = float(ms)
        else:
            require(len(tokens)<=192,"Budget exceeded")
        answers = []
        for i in range(len(REVISED)):
            row = probe(next(source),meta,REVISED)
            require((row["index"],row["stage"],row["depth"])==(i,name,len(tokens)),"Invalid reply")
            answers.append(row)
        results[name] = answers
    require(next(source,None) is None,"Extra data")
    return meta,list(map(int,header)),ids,results


def score(src,out):
    info, sequences, replies = {}, {}, {}
    scores, flat, comparisons = [],[],{}
    for engine in ("native","c3"):
        for where in ("buried","late"):
            key = engine+"-"+where
            full = key+"-full"
            bounded = key+"-views"
            a,h,x,y = collect(src/full)
            b,h2,z,w = collect(src/bounded)
            info[full],info[bounded] = a,b
            require((a["offset"],a["length"],a["gpu"],h)==(b["offset"],b["length"],b["gpu"],h2),"Pair")
            expected = views(x["full"],h,a["offset"],a["length"])
            sequences[key] = {**x,**z}
            require(sequences[key]==expected,"State selection")
            replies[key] = {**y,**w}
            for name,rows in replies[key].items():
                flat.extend(rows)
                scores.append(dict(engine=engine, placement=where, state=name,
                                   tokens=len(expected[name]), **inspect_view(rows)))
        left,right = [sequences[engine+"-"+mode] for mode in ("buried","late")]
        require(Counter(left["full"])==Counter(right["full"]),"Different stimulus")
        require(left["marked"]==right["marked"] and left["initial"]==right["initial"],"State mismatch")
        moved = info[engine+"-buried-full"]
        start,n = moved["offset"],moved["length"]
        require(left["full"][:start]+left["full"][start+n:]+left["full"][start:start+n]==right["full"],
                "Order changed outside the revision")
    require(len({m["build_sha256"] for m in info.values()})==1,"Mixed builds")
    for where in ("buried","late"):
        a,b = "native-"+where,"c3-"+where
        require(sequences[a]==sequences[b],"Tokenization mismatch")
        for arm in ("-full","-views"):
            require(info[a+arm]["gpu"]==info[b+arm]["gpu"] and info[a+arm]["end"]<=info[b+arm]["start"],
                    "Matched native run must precede C3")
        comparisons[where] = {k:paired(rows,replies[b][k]) for k,rows in replies[a].items()}
    out.mkdir(parents=True)
    write_csv(out/"answers.csv",flat)
    write_csv(out/"scores.csv",scores)
    (out/"evidence.json").write_text(json.dumps(dict(checks=comparisons,runs=info),indent=2)+"\n")
    # Both engines were checked against these token sequences.
    histories = {k:sequences["native-"+k]["full"] for k in ("buried","late")}
    (out/"histories.json").write_text(json.dumps(histories)+"\n")
    print(comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    score(args.src,args.out)

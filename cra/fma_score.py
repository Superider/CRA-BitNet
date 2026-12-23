"""Check FMA-01 artifacts, grade every output, and compare exact ID sequences."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

from fma_cases import QUESTIONS, HEADER, question, filler
from run import SOURCE_SHA, COMPRESSED_SHA, sha


def require(ok, text):
    if not ok:
        raise ValueError(text)


def grade(raw, item):
    name, task, _, expected, old = item
    text = bytes.fromhex(raw).decode("utf-8","replace")
    first = re.search(r"[+-]?[0-9]+", text)
    number = int(first[0]) if first else None
    # Secondary diagnostic only. Do not count an operand as an evaluated sum.
    expr = re.match(r"\s*(\d+)\s*(?:ms\s*)?\+\s*1\s*(?:ms\s*)?=\s*(\d+)", text)
    equation = bool(task=="apply" and expr and int(expr[1])==expected-1 and int(expr[2])==expected)
    return dict(name=name, task=task, target=expected, first=number, correct=number==expected,
                decoy=old is not None and number==old, equation=equation, text_json=json.dumps(text))


def evidence(base):
    info = json.loads(base.with_suffix(".json").read_text())
    require(info["status"]==0 and base.name==info["engine"]+"-"+info["kind"],base)
    for suffix in ("stdout","stderr","input"):
        require(sha(base.with_suffix("."+suffix))==info["sha256"][suffix],f"Changed {base}.{suffix}")
    log = base.with_suffix(".stderr").read_text(errors="replace")
    match = re.search(r"offloaded (\d+)/(\d+) layers",log)
    require(match and int(match[1])>0 and match[1]==match[2],"Partial offload")
    mem = re.search(r"CUDA0 KV buffer size =\s*([\d.]+) MiB",log)
    ctx = re.search(r"llama_context: n_ctx\s*=\s*(\d+)",log)
    require(mem and ctx and int(ctx[1])==info["capacity"],"Unverified GPU KV")
    info.update(kv_mib=float(mem[1]), layers=int(match[1]))
    native = info["engine"]=="native"
    require(info["model_sha256"]==(SOURCE_SHA if native else COMPRESSED_SHA),"Wrong checkpoint")
    require(info["settings"]==dict(CUDA_VISIBLE_DEVICES=str(info["gpu"]),GGML_CUDA_I2S_MODE="2" if native else "3",
                CRA_REUSE=None if native else "3", CRA_PROMPT=None if native else "8",
                CRA_DECODE_TILE="0" if native else "64", OMP_NUM_THREADS="8"),"Wrong mode")
    return info


def probe(line, info, items):
    tag,stage,depth,i,n,ms,raw,*ids = line.split()
    require(tag=="PROBE" and raw.endswith("-") and 0<=int(i)<len(items),"Invalid row")
    require(0<len(ids)<=info["steps"] and int(depth)+int(n)+info["steps"]<=info["capacity"],"Length")
    return dict(engine=info["engine"], kind=info["kind"], stage=stage, depth=int(depth), index=int(i),
                q_tokens=int(n), ms=float(ms), raw=raw[:-1], ids=" ".join(ids),
                **grade(raw[:-1],items[int(i)]))


def collect(base):
    info = evidence(base)
    compact = info["kind"]=="compact"
    noise = filler("archive" if compact else info["kind"])
    lines = [HEADER.encode().hex(),noise.encode().hex(),str(len(QUESTIONS))]
    lines.extend(question(q[2]).encode().hex() for q in QUESTIONS)
    require(base.with_suffix(".input").read_bytes()==("\n".join(lines)+"\n").encode(),"Inputs changed")
    source = iter(base.with_suffix(".stdout").read_text().splitlines())
    tag,*ids = next(source).split()
    require(tag=="HEADER" and ids,"Invalid header")
    live = len(ids)
    info.update(extensions=[],header=list(map(int,ids)))
    events = [("short",live)]
    if compact:
        events.append(("replay",live))
    else:
        events.extend([("full",d) for d in [512,1536,3072,3968]]+[("trim",live),("empty",1)])
    last = live
    rows = []
    for stage,depth in events:
        if stage=="full":
            ext,lo,hi,ms = next(source).split()
            require((ext,int(lo),int(hi))==("EXTEND",last,depth),"Wrong prefix")
            info["extensions"].append(dict(begin=last,end=depth,ms=float(ms)))
            last = depth
        for i in range(len(QUESTIONS)):
            row = probe(next(source),info,QUESTIONS)
            require((row["stage"],row["depth"],row["index"])==(stage,depth,i),"Missing or reordered row")
            rows.append(row)
    require(next(source,None) is None,"Extra output")
    return info,rows


def paired(left,right):
    require(len(left)==len(right) and all((a["index"],a["q_tokens"])==(b["index"],b["q_tokens"])
            for a,b in zip(left,right)),"Unpaired answers")
    return dict(n=len(left), same_ids=sum(a["ids"]==b["ids"] for a,b in zip(left,right)),
                same_first=sum(a["first"]==b["first"] for a,b in zip(left,right)),
                lost=sum(a["correct"] and not b["correct"] for a,b in zip(left,right)),
                gained=sum(b["correct"] and not a["correct"] for a,b in zip(left,right)))


def summarize(rows):
    short = rows[:len(QUESTIONS)]
    for start in range(0,len(rows),len(short)):
        part = rows[start:start+len(short)]
        first = part[0]
        result = {k:first[k] for k in ("engine","kind","stage","depth")}
        reads = {r["name"] for r in part if r["task"]=="read" and r["correct"]}
        for task in ("goal","read","apply","control"):
            result[task] = sum(r["correct"] for r in part if r["task"]==task)
        result.update(archive_reads=sum(r["decoy"] for r in part if r["task"]=="read"),
                      archive_apply=sum(r["decoy"] for r in part if r["task"]=="apply"),
                      apply_given_read=sum(r["correct"] and r["name"] in reads for r in part if r["task"]=="apply"),
                      equations=sum(r["equation"] for r in part),missing=sum(r["first"] is None for r in part),
                      mean_ms=round(mean(r["ms"] for r in part),2),**paired(short,part))
        yield result


def write_csv(path,rows):
    with path.open("x",encoding="utf8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(src,out):
    settings, runs, stats, checks = {}, {}, [], {}
    for engine in ["native","c3"]:
        for kind in ["neutral","archive"]+(["compact"] if engine=="c3" else []):
            key = engine+"-"+kind
            meta,rows = collect(src/key)
            settings[key],runs[key] = meta,rows
            stats.extend(summarize(rows))
    require(len({v["build_sha256"] for v in settings.values()})==1,"Mixed binaries")
    require(len({tuple(v["header"]) for v in settings.values()})==1,"Mixed tokenizations")
    for kind in ["neutral","archive"]:
        a,b = ("native-"+kind,"c3-"+kind)
        require(settings[a]["gpu"]==settings[b]["gpu"] and settings[a]["end"]<=settings[b]["start"],"Run order")
        checks[kind+"_native_vs_c3"] = paired(runs[a],runs[b])
    n = len(QUESTIONS)
    for k,rows in runs.items():
        if k!="c3-compact":
            checks[k+"_short_vs_trim"] = paired(rows[:n],rows[-2*n:-n])
        checks[k+"_vs_compact_short"] = paired(rows[:n],runs["c3-compact"][:n])
    checks["compact_vs_replay"] = paired(runs["c3-compact"][:n],runs["c3-compact"][n:])
    for engine in ["native","c3"]:
        checks[engine+"_empty"] = paired(runs[engine+"-neutral"][-n:],runs[engine+"-archive"][-n:])
    out.mkdir(parents=True)
    write_csv(out/"answers.csv",[r for run in runs.values() for r in run])
    write_csv(out/"scores.csv",stats)
    (out/"evidence.json").write_text(json.dumps(dict(checks=checks,runs=settings),indent=2)+"\n")
    print(checks)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    main(args.src,args.out)

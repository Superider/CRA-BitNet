"""Report capability changes separately from token parity. Unreviewed responses block scoring."""
import csv
import json
from pathlib import Path
import argparse
from qualify import questions


def load(path, version, rows):
    meta = json.loads((path/"run.json").read_text())
    answers = [json.loads(line) for line in (path/"answers.jsonl").read_text().splitlines()]
    if meta["questions"]!=version or [a["id"] for a in answers]!=[r["id"] for r in rows]:
        raise ValueError(f"{path}: wrong suite, order or missing responses")
    return meta, answers


def grades(path, answers, native=None):
    with (path/"grades.csv").open(encoding="utf8",newline="") as f:
        marks = {row["id"]:row for row in csv.DictReader(f)}
    result = []
    for a in answers:
        row = marks.get(a["id"])
        if not row or row["answer"] != a["answer"] or row["correct"] not in ("0","1"):
            if native and a["answer"] == native[0][len(result)]["answer"]:
                result.append(native[1][len(result)])
                continue
            raise ValueError(f"Review {a['id']} in {path}/grades.csv")
        result.append(int(row["correct"]))
    return result


def score(args):
    version, rows = questions()
    base = args.native
    meta, reference = load(base,version,rows)
    if meta["mode"]!="native":
        raise ValueError("Expected native first")
    initial = grades(base,reference)
    prev, prev_grades = reference,initial
    domains = list(dict.fromkeys(r["domain"] for r in rows))
    report = []
    matrix = [dict(r,native_answer=a["answer"],native_correct=g) for r,a,g in zip(rows,reference,initial)]
    for path in [base]+args.candidates:
        run, answers = load(path,version,rows)
        mode = path.name
        if path==base:
            flags = initial
        else:
            if (path/"grades.csv").exists():
                flags = grades(path,answers,(reference,initial))
            else:
                pending = [a["id"] for a,b in zip(answers,reference) if a["answer"]!=b["answer"]]
                if pending:
                    raise ValueError(f"Review changed answers in {path}/grades.csv: {pending}")
                flags = initial
            for row,a,g in zip(matrix,answers,flags):
                row[mode+"_answer"] = a["answer"]
                row[mode+"_correct"] = g
        summary = dict(stage=mode, mode=run["mode"], same_binary=meta["exe"]==run["exe"],
                       correct=sum(flags), domains={})
        for domain in domains:
            ix = [i for i,r in enumerate(rows) if r["domain"]==domain]
            metric = dict(correct=sum(flags[i] for i in ix))
            for tag,other,baseline in (("native",reference,initial),("previous",prev,prev_grades)):
                metric[tag] = dict(lost=[rows[i]["id"] for i in ix if flags[i]<baseline[i]],
                                   gained=[rows[i]["id"] for i in ix if flags[i]>baseline[i]],
                                   still_wrong=[rows[i]["id"] for i in ix if not flags[i] and not baseline[i]],
                                   changed_text=[rows[i]["id"] for i in ix if answers[i]["answer"]!=other[i]["answer"]],
                                   changed_ids=[rows[i]["id"] for i in ix if answers[i]["ids"]!=other[i]["ids"]])
            summary["domains"][domain] = metric
        prev, prev_grades = answers,flags
        report.append(summary)
        print(mode,sum(flags),[m["correct"] for m in summary["domains"].values()])
    args.output.mkdir()
    with (args.output/"matrix.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(matrix[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(matrix)
    (args.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    losses = {s["stage"]: sorted({item for d in s["domains"].values()
                                  for side in ("native", "previous") for item in d[side]["lost"]})
              for s in report[1:]}
    if getattr(args, "gate", False) and any(losses.values()):
        raise SystemExit(f"Retention failed. Lost questions by stage: {losses}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("native",type=Path)
    p.add_argument("candidates",type=Path,nargs="*")
    p.add_argument("--gate", action="store_true", help="Exit nonzero on lost answers after saving results")
    score(p.parse_args())

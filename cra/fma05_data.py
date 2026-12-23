"""Generate flat FMA-05 episodes. Templates and target IDs stay outside inference."""
import argparse
import json
from pathlib import Path
import numpy as np
from fma04_data import NAMES, EXE, SOURCE_SHA, encode, features, check_model, sha
from fma04_varied import varied

UNSEEN = """London Paris Berlin Madrid Rome Dublin Sydney York Milan Denver Boston
Chicago Dallas Atlanta Austin Phoenix Seattle Miami Houston Detroit Toronto Tokyo
Mars Venus Saturn Mercury Jupiter Pluto Neptune Orion Apollo Nova Atlas Ruby
Jack John Jane David Kate Alice Bob Fred George Mary Sam Lisa Paul Mark James""".split()
TRAIN = ["{f} =","{f} is","{f} is now","{f} should be","{f} has been set to",
         "{f} currently equals","{f} setting is","{f} is set to","{f} uses the number"]
TEST = ["{f} now equals","{f} has the setting","{f} is currently set at","{f} number is now"]
ASK = ["What is the {s} {f} for {k}?", "Tell me the {f} for {k}.",
       "For {k}, what is the {s} {f}?", "Give the {s} {f} of {k}."]
NEW_ASK = ["Which {f} is in use for {k}?", "For {k}, report the {s} {f}."]
NEGATIVE = ["Can you explain {word}?", "Why do people study {word}?",
            "Please write a sentence about {word}.", "What is the purpose of {word}?",
            "How are you today?", "Could you describe {word} briefly?"]
TOPICS = "woodwork travel music hiking programming design painting architecture gardening photography".split()


def generate(rng,names,split,i):
    row = varied(rng,names,split,i)
    keep = split=="train"
    field,status = ("timeout","LIVE") if i%2 else ("port","Current")
    formats = TRAIN if keep else TEST
    lines = []
    for line in row["history"].splitlines():
        tag,key,_,_,value = line.split()
        phrase = rng.choice(formats).format(f=field)
        lines.append(f"{tag} {key} {phrase} {value}\n")
    row["history"] = "".join(lines)
    text = rng.choice(ASK if keep else NEW_ASK).format(k=row["key"],f=field,s=status)
    if keep and i%5==0:
        text = rng.choice(NEGATIVE).format(word=rng.choice(TOPICS))
        row.update(role="negative",target=None)
    elif not keep or rng.random()<.75:
        text += " Reply with just the number."
    row["query"] = "Human: "+text+"\n\nBITNETAssistant:"
    return row


def prepare(out,model,digest,exe):
    check_model(model,digest)
    out.mkdir(parents=True)
    vocab,names = encode(exe,model,[" "+s for s in NAMES+UNSEEN],out/"names.log")
    one = [k for k,ids in zip(NAMES+UNSEEN,names) if len(ids)==2]
    train = [k for k in NAMES if k in one]
    np.random.default_rng(406).shuffle(train)
    # Reserve the old FMA-04 split too.
    split = dict(train=train[16:],held=[k for k in UNSEEN if k in one])
    if len(split["train"])<48 or len(split["held"])<16 or set(train)&set(split["held"]):
        raise ValueError("Expand disjoint pools of single-token identifiers")
    rng = np.random.default_rng(505)
    rows = [generate(rng,split[part],part,i) for part,n in (("train",3200),("held",64)) for i in range(n)]
    texts = list(dict.fromkeys(str(r[k]) for r in rows for k in ("history","query","target") if r[k] is not None))
    _,ids = encode(exe,model,texts,out/"tokenizer.log")
    tokens = dict(zip(texts,ids))
    with (out/"episodes.jsonl").open("x",newline="\n") as f:
        for r in rows:
            h = tokens[r["history"]]
            y = [-1] if r["target"] is None else tokens[str(r["target"])][1:]
            if len(y)!=1 or (y[0]!=-1 and y[0] not in h):
                raise ValueError("Need a single-token target in the history")
            r.update(h=h,q=tokens[r["query"]],y=y[0])
            f.write(json.dumps(r)+"\n")
    meta = features(model,out,vocab)
    meta.update(model=digest,exe=sha(exe),numpy=np.__version__,names=split,episodes=sha(out/"episodes.jsonl"))
    (out/"data.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(len(rows),len(split["train"]),len(split["held"]),meta["episodes"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--sha",default=SOURCE_SHA)
    p.add_argument("--exe",type=Path,default=EXE)
    a = p.parse_args()
    prepare(a.out,a.model,a.sha,a.exe)

"""Deterministic episode generator and checkpoint-specific feature extraction."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from run import ROOT, SOURCE_SHA, check_model, environment, sha
from convert import directory

EXE = ROOT/"build-c3/bin/cra-bitnet.exe"
D, F, L = 64, 128, 8
NAMES = """Red Blue Green Black White Yellow Purple Brown Orange Gold Silver Gray Pink
Stone Water Light Dark Rock Ice Salt Sand Sun Moon Star Earth Air Fire Wind River
North South East West Winter Spring Summer Fall Morning Night Day King Queen Prince
House Tree Road Town City Point First Second Third Team New Old Main Left Right
Bird Fish Wolf Bear Fox Cat Dog Tiger Lion Horse Rose Apple Lemon Music Game Happy
Strong Clear Deep Warm Cold Soft Steel Iron Glass Paper Wood Dust Storm Cloud Rain
Sea Field Hill Bridge Forest Beach Book Page Story Alpha Beta Delta Echo Hotel Golf
Space Tower Arrow Magic Metal Garden Castle Island Valley Ocean Copper Blueberry
Sage Pearl Frost Dawn Crane Moss Pineapple Clay Sunlight Oak Violetwood Pilot
Anchor Brick Deck Frame Mask Market Park School Street Mountain Lightship Stonework
Bluebird Greenhouse Dragon Flower Shell Heart Bell Dream Thunder Shadow Key Spark""".split()


def encode(exe,model,strings,log,gpu=0):
    env = environment(gpu)
    info = {}
    with model.open("rb") as f:
        directory(f,info)
    if info.get("tokenizer.ggml.pre") or info.get("tokenizer.ggml.model")!="gpt2":
        env["CRA_EMBEDDED_TOKENIZER"]="1"
    else:
        env.pop("CRA_EMBEDDED_TOKENIZER",None)
    with log.open("xb") as err:
        result = subprocess.run([exe,"encode",model,"1"],env=env,stderr=err,check=True,
                                input="".join(s.encode().hex()+"\n" for s in strings).encode(),
                                stdout=subprocess.PIPE)
    records = result.stdout.decode().splitlines()
    tag,n = records.pop(0).split()
    if tag!="VOCAB" or len(records)!=len(strings):
        raise ValueError("Wrong tokenizer record count")
    tokens = []
    for record in records:
        tag,*ids = record.split()
        if tag!="TOKENS" or len(ids)<2:
            raise ValueError("Invalid tokenizer response")
        tokens.append(list(map(int,ids)))
    return int(n),tokens


def features(model,out,vocab):
    info = {}
    with model.open("rb") as f:
        head,entries = directory(f,info)
    _,kind,offset,(width,rows) = entries[info["names"].index("token_embd.weight")]
    if kind not in (0,1) or rows!=vocab or width<F:
        raise ValueError("Need FP32 or FP16 token embeddings aligned to vocabulary")
    emb = np.memmap(model,mode="r",dtype="<f2" if kind==1 else "<f4",
                    offset=len(head)+offset,shape=(rows,width))
    cols = np.random.default_rng(404).choice(width,F,replace=False)
    x = np.ascontiguousarray(emb[:,cols],dtype=np.float32)
    x -= x.mean(0)
    x /= np.maximum(x.std(0),1e-6)
    x = np.clip(x,-4,4)
    code = np.random.default_rng(405).integers(0,2,size=(rows,D),dtype=np.int8)
    code = (code.astype("f")*2-1)/np.sqrt(np.float32(D))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite embedding")
    with (out/"basis.bin").open("xb") as f:
        np.array([vocab,F,D,L],dtype="<i4").tofile(f)
        x.astype("<f4").tofile(f)
        code.astype("<f4").tofile(f)
    return dict(width=width,vocab=vocab,columns=cols.tolist(),basis=sha(out/"basis.bin"))


def episode(rng,names,split,i):
    keys = rng.choice(names,4,replace=False).tolist()
    vals = rng.choice(np.arange(10,100),9,replace=False).tolist()
    field,yes,no = ("timeout","LIVE","ARCHIVE") if i%2 else ("port","Current","Expired")
    lines = [f"{yes} {k} {field} = {v}.\n" for k,v in zip(keys,vals)]
    truth = dict(zip(keys,vals[:4]))
    for j in range(3):
        a = keys[j]
        lines.append(f"{no} {a} {field} = {vals[4+j]}.\n")
        if j<2:
            lines.append(f"{yes} {a} {field} = {vals[7+j]}.\n")
            truth[a] = vals[7+j]
    lines.append(f"{yes} {keys[1]} {field} = {vals[1]}.\n")
    truth[keys[1]] = vals[1]
    k = keys[int(rng.integers(4))] if split=="train" else keys[(i//2)%4]
    q = f"What is the {yes} {field} for {k}? Reply with just the number."
    return dict(split=split,id=i,key=k,role=["overwrite","restore","noise","stable"][keys.index(k)],
                history="".join(lines),query="Human: "+q+"\n\nBITNETAssistant:",target=truth[k])


def prepare(args):
    out = args.out
    check_model(args.model,args.sha)
    out.mkdir(parents=True)
    vocab,names = encode(args.exe,args.model,[" "+k for k in NAMES],out/"names.log")
    single = [k for k,ids in zip(NAMES,names) if len(ids)==2]
    if len(single)<64:
        raise ValueError("Supply more single-token names in NAMES")
    rng = np.random.default_rng(406)
    rng.shuffle(single)
    splits = {"train":single[16:],"held":single[:16]}
    meta = features(args.model,out,vocab)
    meta.update(model=args.sha,names=splits,exe=sha(args.exe),numpy=np.__version__)
    samples = [episode(rng,names,split,i) for split,names in splits.items()
               for i in range(2048 if split=="train" else 64)]
    strings = list(dict.fromkeys(str(r[k]) for r in samples for k in ("history","query","target")))
    _,encoded = encode(args.exe,args.model,strings,out/"episodes.log")
    mapping = dict(zip(strings,encoded))
    with (out/"episodes.jsonl").open("x",encoding="ascii",newline="\n") as f:
        for r in samples:
            target = mapping[str(r["target"])][1:]
            if len(target)!=1 or target[0] not in mapping[r["history"]]:
                raise ValueError("Target must be one token present in the history")
            r.update(h=mapping[r["history"]],q=mapping[r["query"]],y=target[0])
            f.write(json.dumps(r)+"\n")
    meta["episodes"] = sha(out/"episodes.jsonl")
    (out/"data.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(vocab,len(single),len(samples),meta["basis"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--sha",default=SOURCE_SHA)
    p.add_argument("--exe",type=Path,default=EXE)
    prepare(p.parse_args())

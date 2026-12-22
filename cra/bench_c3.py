"""TRA-C3 exact end-to-end comparisons. Each run creates a fresh results folder."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess

import numpy as np
from convert import sha
from run import DEFAULT, SOURCE_SHA, COMPRESSED_SHA, check_model, environment
from validate import cases


def trial(exe, folder, gpu, name, model, mode, steps, prefix, text, trace, env=None):
    if env is None:
        env = environment(gpu, longer=prefix == 128, reuse=0 if mode=="i2s" else 3, tile=0 if mode=="i2s" else 8)
        env["CRA_DECODE_TILE"] = "64" if mode=="tile" else "0"
        env.pop("CRA_EMBEDDED_TOKENIZER",None)
    if trace:
        env["CRA_STATS"] = "1"
    output = folder/(name+".bin")
    cmd = [exe,"bench",model,str(steps),"1",output]
    if text:
        cmd[1] = "validate"
        cmd.append(str(prefix))
    proc = subprocess.run(cmd,env=env,input=text.encode(),capture_output=True)
    (folder/(name+".stderr")).write_bytes(proc.stderr)
    (folder/(name+".stdout")).write_bytes(proc.stdout)
    proc.check_returncode()
    layers = re.search(rb"offloaded (\d+)/(\d+) layers",proc.stderr)
    if not layers or layers[1]!=layers[2] or int(layers[1])==0:
        raise RuntimeError("Incomplete CUDA offload")
    rows = [s.split(",") for s in proc.stdout.decode().splitlines() if re.match(r"^0,\d+,",s)]
    ids = [list(map(int,r[5].split())) for r in rows]
    counts = [int(r[2]) for r in rows]
    if len(rows)!=(1 if prefix else 4) or (prefix and counts!=[prefix]) or any(len(r)!=steps+1 for r in ids):
        raise RuntimeError("Wrong prompt or generation length")
    logits = np.memmap(output,dtype="<f4",mode="r")
    if logits.size%np.size(ids) or not np.isfinite(logits).all():
        raise RuntimeError("Invalid logits")
    if not np.array_equal(logits.reshape(*np.shape(ids),-1).argmax(-1),ids):
        raise RuntimeError("Greedy choices disagree with recorded logits")
    return dict(mode=mode,layers=int(layers[1]),inputs=counts,ids=ids,logits=logits.size,
                digest=sha(output),decode_ms=[float(r[4]) for r in rows],prompt_ms=[float(r[3]) for r in rows])


def main(a):
    synthetic = json.loads((a.root/"synthetic.json").read_text())
    models = [(a.source, DEFAULT), (a.root/"synthetic.gguf",a.root/"synthetic.cra5")]
    for pair,hashes in zip(models,[(SOURCE_SHA,COMPRESSED_SHA),
                                   (synthetic["source_sha256"],synthetic["compressed_sha256"])]):
        for path,digest in zip(pair,hashes):
            check_model(path,digest)
    folder = a.root/a.run
    folder.mkdir()
    plan = [("synthetic","",0,8,["i2s","base","tile"]),
            ("mixed","",0,8,["i2s","tile","base"]),
            ("code","",128,64,["base","tile","tile","base","base","tile"])]
    for name,text,prefix,steps in cases()[1:]:
        plan.append((name,text,prefix,16 if name=="notes" else steps,
                     ["tile","base"] if name=="notes" else ["base","tile"]))
    for case,text,prefix,steps,modes in plan:
        trials=[]
        for i,mode in enumerate(modes):
            model=models[int(case=="synthetic")][int(mode!="i2s")]
            t=trial(a.exe,folder,a.gpu,f"{case}-{i}-{mode}",model,mode,steps,prefix,text,case=="synthetic")
            if trials and any(t[key]!=trials[0][key] for key in ("digest","inputs","ids")):
                raise RuntimeError("Mismatch in "+case+" "+mode)
            trials.append(t)
            print(case,mode,round(1000/statistics.mean(t["decode_ms"]),3),flush=True)
        rates={}
        for mode in dict.fromkeys(modes):
            subset=[t for t in trials if t["mode"]==mode]
            rates[mode]=dict(decode=1000/statistics.mean(v for t in subset for v in t["decode_ms"]),
                             prefill=1000*sum(sum(t["inputs"]) for t in subset)/sum(sum(t["prompt_ms"]) for t in subset))
        report=dict(case=case,exe=sha(a.exe),gpu=a.gpu,steps=steps,rates=rates,trials=trials)
        (folder/(case+".json")).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--run",default="paired")
    p.add_argument("--gpu",type=int,default=1)
    p.add_argument("--exe",type=Path,default=Path("build-cra/bin/cra-bitnet.exe"))
    main(p.parse_args())

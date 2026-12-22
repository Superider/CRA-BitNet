"""Verify recorded logit digests, archive raw evidence and emit a compact run index."""
import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
from convert import sha


def main(root):
    folder = root/"paired"
    tests = {}
    for case in ("synthetic","mixed","code","notes","config"):
        data = json.loads((folder/(case+".json")).read_text())
        trials = data["trials"]
        for i,t in enumerate(trials):
            assert t["digest"] == trials[0]["digest"] == sha(folder/f"{case}-{i}-{t['mode']}.bin")
            assert t["ids"] == trials[0]["ids"]
        base, tile = (data["rates"][key]["decode"] for key in ("base","tile"))
        tests[case] = dict(rates=data["rates"], gain_pct=100*(tile/base-1),
                           logits=trials[0]["logits"], choices=np.size(trials[0]["ids"]))
    raw = {}
    archive = root.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_STORED) as z:
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix in (".bin",".json",".stderr",".stdout",".log",".txt",".out",".err"):
                name = file.relative_to(root).as_posix()
                raw[name] = sha(file)
                z.write(file,name)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == set(raw)
        for name,digest in raw.items():
            with z.open(name) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError(name)
    result = dict(tests=tests, raw=raw, archive=archive.name, bytes=archive.stat().st_size,
                  sha256=sha(archive), numpy=np.__version__, python=platform.python_version(),
                  gpu=subprocess.check_output(["nvidia-smi","-i",str(data["gpu"]),"--query-gpu=name,driver_version",
                                               "--format=csv,noheader"],text=True).strip())
    with (root/"index.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(len(raw),archive.stat().st_size,tests)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

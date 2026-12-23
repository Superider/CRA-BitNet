"""Archive local logs separately from the public numeric evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from run import sha
from fma_score import require


def archive(folder,out):
    recorded = json.loads((out/"evidence.json").read_text())["runs"]
    files = {}
    for stem,meta in recorded.items():
        files[stem+".json"] = sha(folder/(stem+".json"))
        for ext,digest in meta["sha256"].items():
            files[stem+"."+ext] = digest
    for sub in ("q100","review"):
        for f in sorted((folder/sub).glob("*")):
            if f.is_file():
                files[sub+"/"+f.name] = sha(f)
    path = folder.with_suffix(".zip")
    with ZipFile(path,"x",compression=ZIP_DEFLATED) as z:
        for name,digest in files.items():
            require(sha(folder/name)==digest,name)
            z.write(folder/name,name)
    with ZipFile(path) as z:
        require(set(z.namelist())==set(files),"Incomplete archive")
        for name,digest in files.items():
            require(hashlib.sha256(z.read(name)).hexdigest()==digest,name)
    result = dict(archive=path.name,bytes=path.stat().st_size,sha256=sha(path),files=files)
    with (out/"archive.json").open("x") as dest:
        dest.write(json.dumps(result,indent=2)+"\n")
    print(path,len(files),result["sha256"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    archive(a.folder,a.out)

"""Work estimates for TRA-C1. Only the original CRA5 path was timed."""
import json
from pathlib import Path
import statistics
import sys
from run import sha, executable


def summarize(census, ms, dot):
    result = {}
    for w in (1,2,3):
        for scope in ("32","256","projection","pooled"):
            arrays = [x for key,x in census["projections"].items()
                      if scope != "pooled" or key.split(".")[1] in ("attn_output","ffn_down")]
            if scope == "pooled":
                arrays += list(census["pools"].values())
            rows = [[r for r in a if r["width"]==w][{"32":0,"256":1}.get(scope,-1)] for a in arrays]
            n,u,v,tail = [sum(r[k] for r in rows) for k in ("instances","raw","folded","tail")]
            codes = n*w+tail
            assert codes == sum(r[0]["instances"] for r in census["projections"].values())
            saved = (n-v)*w/codes
            result[f"{w}/{scope}"] = dict(codes=codes, instances=n, distinct=u, folded=v, tail=tail,
                exact_fraction=(n-u)*w/codes, folded_fraction=saved,
                ideal_ms_saved=dot*saved if w>1 else None, ideal_tps=1000/(ms-dot*saved) if w>1 else None,
                traffic_ratio=((3*w+2)*v+4*n+3*tail)/(3*codes) if w>1 else None,
                storage_ratio=(w*v+2*n+tail)/codes if w>1 else None)
    return result


def main(root):
    root = Path(root)
    scan = json.loads((root/"census.json").read_text())
    runs = {}
    for path in sorted(root.glob("trace*/clean.stdout")):
        rows = [s.split(",") for s in path.read_text().splitlines() if ",0,128," in s]
        assert len(rows)==5 and len({row[5] for row in rows})==1
        runs[path.parent.name] = [float(row[4]) for row in rows]
    ms = statistics.mean(x for values in runs.values() for x in values)
    long_rows = [s.split(",") for s in (root/"long.stdout").read_text().splitlines() if ",0,128," in s]
    assert len(long_rows)==5 and len({r[5] for r in long_rows})==1
    assert len(long_rows[0][5].split())==33
    assert (root/"long.bin").stat().st_size == 33*128256*4
    for p in root.glob("trace*/clean.bin"):
        assert p.stat().st_size == 9*128256*4
        assert p.read_bytes() == (root/"long.bin").read_bytes()[:p.stat().st_size]
    long_ms = [float(r[4]) for r in long_rows]
    profiles = list(root.glob("trace*/profile.json"))
    if profiles:
        p = json.loads(profiles[-1].read_text())
        source = profiles[-1].parent.name
        kernels = p["kernels"]["decode"]
    else:
        source = "historical CUDA0 prompt-profile.json packed8"
        kernels = json.loads((Path(__file__).parent/"results/prompt-profile.json").read_text())["packed8"]["decode"]
    dot = kernels["cra_dot"]["ms"]/8
    result = dict(binary=sha(executable()), clean=runs, ms=ms, tps=1000/ms, profile=source,
                  kernels=kernels, dot_ms=dot, rows=summarize(scan,ms,dot))
    result["long_ms"] = long_ms
    result["long_tps"] = 1000/statistics.mean(long_ms)
    result["sha256"] = {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*"))
                        if p.is_file() and p.name != "budget.json"}
    with (root/"budget.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])

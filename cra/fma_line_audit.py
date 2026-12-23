"""Render selected rows in the two single-segment synthetic port histories."""
import json
from pathlib import Path
import sys

from fma_selection_cases import challenge, pressure, ITEMS
from fma_score import require, write_csv


def audit(root):
    data = json.loads((root/"positions.json").read_text())
    result = []
    for name,source in (("ports",challenge()),("pressure",pressure())):
        ids = data["histories"][name]
        # These two frozen prompts end every line with the same period-newline token.
        ends = [i+1 for i,t in enumerate(ids) if t==ids[-1]]
        lines = source.splitlines()
        require(len(ends)==len(lines) and all(s.endswith(".") for s in lines),"Unknown line format")
        for q,pick in zip(ITEMS,data["picks"][name+"-auto"],strict=True):
            selected = set(pick)
            kept = []
            for i,(lo,hi) in enumerate(zip([0]+ends,ends)):
                span = set(range(lo,hi))
                require(not (span & selected) or span<=selected,"Partial line")
                if span<=selected:
                    kept.append(i)
            result.append(dict(case=name,key=q[0],lines=" ".join(map(str,kept)),
                               content=json.dumps([lines[i] for i in kept])))
    write_csv(root/"selected_lines.csv",result)


if __name__=="__main__":
    audit(Path(sys.argv[1]))

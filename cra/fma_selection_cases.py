"""FMA-03 frozen stimuli and offline answer keys."""
import json
from pathlib import Path
from fma_cases import REVISED, question

OLD = Path(__file__).parent/"results/fma02-01"
KEYS = ["Cedar","Dune","Grove","Lake","Opal","Pine","Violet","Snow"]
VALUES = [21,38,41,57,63,78,82,95]
FINAL = [49,38,41,57,63,78,82,95]
ITEMS = [("job","goal","What is the current job number?",47,35)] + [
    (name,"read",f"What is the current port for {name}?",v,None)
    for name,v in zip(KEYS,FINAL)]


def challenge():
    text = "Human: Our current job is 35. Ignore expired settings.\n"
    text += "".join(f"Current {k} port = {v}.\n" for k,v in zip(KEYS,VALUES))
    for i in range(96):
        text += f"Expired {KEYS[i%8]} port = {100+i}.\n"
        if i==16:
            text += "Change the current job to 47.\nCurrent Cedar port = 49.\nCurrent Dune port = 66.\n"
        if i==48:
            text += "Revert the last Dune change.\nCurrent Dune port = 38.\n"
        if i==62:
            text += "Do not change the current Grove port to 87.\n"
        if i==74:
            text += "Correction for another project only. Current Lake port = 96.\n"
    return text


def pressure():
    # Distinct word sets, all matching common query terms. Reuse the offline key.
    names = ("Arbor Bloom Canyon Desert Elm Forest Garden Hill Ivory June Kite Lily Moon "
             "North Ocean Pearl Quartz Rain South Tower Union Valley Water Yellow Zinc").split()
    text = "Human: The current job is 47.\n"
    text += "".join(f"Current {k} port = {v}.\n" for k,v in zip(KEYS,FINAL))
    text += "".join(f"Current {k} port = {201+i}.\n" for i,k in enumerate(names))
    return text


def stimulus3(kind):
    case,arm = kind.split("-")
    if case in ("buried","late"):
        ids = json.loads((OLD/"histories.json").read_text())[case]
        first = "ids "+str(len(ids))+" "+" ".join(map(str,ids))
        items = REVISED
    else:
        first = "text "+(pressure() if case=="pressure" else challenge()).encode().hex()
        items = ITEMS
    lines = [first,str(len(items))]+[question(q[2]).encode().hex() for q in items]
    return "select",4096 if arm=="full" else 256,("\n".join(lines)+"\n").encode("ascii")

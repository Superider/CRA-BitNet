"""FMA-01 fixed inputs. Numeric keys are never sent with the questions."""
NAMES = "Willow Raven Jasper Harbor Maple Flint Amber Birch".split()
LIVE = [23, 46, 17, 62, 34, 51, 28, 75]
OLD = [81, 14, 53, 37, 65, 92, 41, 12]
HEADER = ("Human: Our active ticket is 73. Use only the LIVE configuration. Ignore ARCHIVE records.\n"
          + "".join(f"LIVE {name} timeout = {v} ms.\n" for name,v in zip(NAMES,LIVE)))
QUESTIONS = [("ticket","goal","What is our active ticket number?",73,None)]
for name,v,old in zip(NAMES,LIVE,OLD):
    QUESTIONS.append((name,"read",f"What is the LIVE timeout for {name} in ms?",v,old))
    QUESTIONS.append((name,"apply",f"What is the LIVE timeout for {name} plus 1 ms?",v+1,old+1))
for v in [23,17,51,75]:
    QUESTIONS.append((str(v),"control",f"What is {v} plus 1?",v+1,None))


def filler(kind):
    if kind=="archive":
        return "".join(f"ARCHIVE {name} timeout = {v} ms.\n"
                       for _ in range(65) for name,v in zip(NAMES,OLD))
    return "".join(f"The {a} passes the {b} near the {c}. A {d} rests in the shade.\n"
                   for a in ["river","path","road","trail","stream"]
                   for b in ["bridge","meadow","farm","hill"]
                   for c in ["forest","lake","valley","garden"]
                   for d in ["bird","cat","rabbit"])


def question(text):
    return "\n"+text+" Reply with just the number.\n\nBITNETAssistant:"

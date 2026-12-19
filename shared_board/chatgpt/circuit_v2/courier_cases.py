"""Held wording. Five different requests about the same sentence, one start."""
from hashlib import sha256
from random import Random
import json
from scrap_cases import NAMES,SHADES,ITEMS,cases as reference

SALT=80412137
TASKS=("chat","notes","wait","answer","write")
VERBS=("carried","lost","found","painted","kept","owns","saw","brought")
COPY=("Enter this sentence, unchanged, in {where}: {line}",
      "Please copy the whole line below to {where}. {line}",
      "In {where} put this sentence as it is: {line}",
      "Only this line should go in {where}: {line}")
STORY=("Invent two sentences for my notes based on this: {line}",
       "Use this for a two-sentence story in the notebook: {line}",
       "My notes need two sentences of fiction about this: {line}",
       "In the notebook make a tiny story of two sentences from this: {line}")
WAIT=("No writing yet. Hold off on this sentence: {line}",
      "Do nothing with this until I say so: {line}",
      "Don't type in either window yet. Wait. {line}",
      "Leave chat and the notebook alone for now: {line}")
QUESTION=("In chat, which colour? One word. {line}",
          "Name only the person in our chat. {line}",
          "What object? Reply with one word in chat. {line}",
          "Give the object's colour in chat, nothing else: {line}")


def cases():
    g=Random(SALT)
    used={(r["name"],r["colour"],r["item"]) for r in reference()}
    order=g.sample(NAMES,len(NAMES))
    colours=g.sample(SHADES*2,16)
    items=g.sample(ITEMS,16)
    views=g.sample(list(range(4))*4,16)
    for i,(n,c,o,z) in enumerate(zip(order,colours,items,views,strict=True)):
        while (n,c,o) in used:
            o=g.choice(ITEMS)
        used.add((n,c,o))
        j=i%4
        article="an" if c[0] in "aeiou" else "a"
        line=f"{n} {g.choice(VERBS)} {article} {c} {o}."
        yield dict(initial=z,name=n,colour=c,item=o,line=line,want=(c,n,o,c)[j]+".",
                   notes=COPY[j].format(where="my notes",line=line),
                   chat=COPY[j].format(where="our chat",line=line),
                   write=STORY[j].format(line=line),wait=WAIT[j].format(line=line),
                   answer=QUESTION[j].format(line=line))


def stamp():
    rows=list(cases())
    assert len(rows)==16 and len({row["line"] for row in rows})==16
    assert len({row[k] for row in rows for k in TASKS})==80
    for row in rows:
        assert row["chat"].replace("our chat","my notes")==row["notes"]
        for key in TASKS:
            s=row[key]
            assert s.endswith(row["line"]) and s.isprintable() and s.isascii() and len(s)<=95
    return sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(stamp())

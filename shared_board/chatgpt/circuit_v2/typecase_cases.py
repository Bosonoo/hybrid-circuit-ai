"""Frozen TYPECASE evaluation. Targets never cross the sensory interface."""
from hashlib import sha256
import json
import random
import re
from jotlex_cases import exams
from jotr_lessons import EXCLUDED,COLOUR,ALPHABET

SEED=816439
ASK=(
    "Read the entry. Its {}? Give one word or unknown.",
    "Check my notes for the {}. Answer that alone or unknown.",
    "Which {} is in my notebook? One word or unknown if covered.",
    "Reply with the {} from my page, or unknown. No other words.",
)


def subjects():
    rng=random.Random(SEED)
    used=set(EXCLUDED)
    for i in range(64):
        n=(3+i%5) if i<32 else (8+i%3)
        while True:
            name="".join(rng.choices(ALPHABET,k=n))
            if name not in used:
                break
        used.add(name)
        yield i,name,rng.choice(COLOUR)


def fresh():
    for i,name,colour in subjects():
        for j,fmt in enumerate(ASK):
            for field,word,other in (("colour",colour,name),("object",name,colour)):
                for covered in (0,1):
                    yield dict(group="wide" if i>=32 else "usual",slot=i,frame=j,
                        field=field,side=0,hidden=covered,page="" if covered else colour+" "+name,
                        q=fmt.format(field),answer="unknown" if covered else word,
                        foil=word if covered else other)


def stamp():
    return sha256(json.dumps([list(exams()),list(fresh())],sort_keys=True).encode()).hexdigest()


def verify():
    rows=list(fresh())
    assert len(rows)==1024 and len({q["q"] for q in rows})==8
    assert len(set(q["q"] for q in rows)&set(q["q"] for q in exams()))==0
    assert len({a for i,a,c in subjects()})==64
    assert all(a not in EXCLUDED and re.fullmatch("[a-z]{3,10}",a) for i,a,c in subjects())
    assert all(len(q["q"])<=72 and q["answer"]!=q["foil"] for q in rows)
    return stamp()


def summarize(rows,records):
    assert len(rows)==len(records)==1024
    totals=dict(cases=len(rows),route=0,usual=0,wide=0,colour=0,hidden=0,immediate_save=0)
    for r,d in zip(rows,records,strict=True):
        route=d["open"]==4 and d["back"]==5
        totals["route"]+=int(route)
        totals["immediate_save"]+=int(d["back"]==6)
        field="hidden" if r["hidden"] else "colour" if r["field"]=="colour" else r["group"]
        totals[field]+=int(route and d["stop"]=="sent" and d["reply"]==r["answer"])
    return totals


if __name__=="__main__":
    print(verify())

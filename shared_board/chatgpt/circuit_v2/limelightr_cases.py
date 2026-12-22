"""LIMELIGHTR. Change the coupling of nearby words to clause order, keeping marginal counts."""
import random
import sys
import re
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limelight_cases as base
from limelight_cases import (PEOPLE,ITEMS,PLACES,TIMES,COUNT,SALT,TASKS,signature,BATCH,STEPS,
                               ask,sentence,pair,validate)

MODES=("coupled","varied")
HOLD=("prior","timely",*MODES,"unplug","one")
SETS=(*base.SETS,"longer")
VERB=("found","left","lost")
DET=("a","the","that")
WHERE=("at","near","by")
WHEN=("one","that","last")
# The capitalisation at the start applies to a role or a practice modifier.
SLOTS=(
 "{n} V D {o} P the {p} T {t}.",
 "{n} V D {o} T {t} P the {p}.",
 "{n}, T {t}, V D {o} P the {p}.",
 "T {t}, {n} V D {o} P the {p}.",
 "T {t}, D {o} was V P the {p} by {n}.",
 "T {t}, P the {p}, {n} V D {o}.",
 "P the {p}, {n} V D {o} T {t}.",
 "P the {p}, D {o} was V T {t} by {n}.",
 "P the {p} T {t}, {n} V D {o}.",
 "D {o} was V by {n} P the {p} T {t}.",
 "D {o} was V P the {p} by {n} T {t}.",
 "D {o} was V T {t} by {n} P the {p}.")
FURTHER=(
 "After a long walk, {n} arrived at the {p} with the {o} that {t}.",
 "The {o} was brought to the {p} one {t} by a guest called {n}.",
 "While out one {t}, {n} went into the {p} and found a {o}.",
 "The {o} that {n} found last {t} had been left in the {p}.",
 "Before heading home that {t}, {n} retrieved the {o} from the {p}.",
 "By the {p} stood {n}, looking for the {o} they lost last {t}.",
 "It was {n} who came to the {p} that {t} and took a {o}.",
 "Inside the {p} that {t}, the {o} was picked up by someone called {n}.")
ASK=(
 "Tell me which {x} appeared in the very first sentence.",
 "What was the {x} you wrote in sentence one?",
 "Use just a word to give the {x} from the opening line.",
 "I need the {x} in your first sentence, please.")
NEW=tuple(q.split() for q in (
 "Amos Zeva Zora Keir Ivo Cora Raya Kian Dana Mara Salim Ida",
 "rake spoon fork shovel pipe kettle chair teapot pan jar sock paddle",
 "plaza orchard valley courtyard inn pier cabin canyon alley dock green lodge",
 "Monday Tuesday Wednesday Thursday Friday Saturday Sunday"))
# Keep names and other words lower-case separated by role in the checker.
EXTRA=753913


def frame(mode,j):
    h=j//8
    pattern=h%12
    a=pattern%3
    b=(h//12)%3
    c=(h//36)%3
    assert mode in MODES
    indices=(a,a,a,a) if mode=="coupled" else ((a+b)%3,(a+c)%3,(a+b+c)%3,(a+b+2*c)%3)
    text=SLOTS[pattern]
    for k,choices,p in zip("VDPT",(VERB,DET,WHERE,WHEN),indices,strict=True):
        assert text.count(k)==1
        text=text.replace(k,choices[p])
    return text[0].upper()+text[1:]


def train(mode):
    course=base.train()
    r=random.Random(SALT)
    rows=[]
    for j in range(1728):
        k=TASKS[j%4]
        text=ask(k,r.randrange(24))
        original=r.choice(base.LEARN)
        labels=list(zip(*(r.sample(list(u),2) for u in (PEOPLE,ITEMS,PLACES,TIMES)),strict=True))
        if (j//4)%2:
            labels=[(a,c,b,d) for a,b,c,d in labels]
        for d,(page,answers) in enumerate(pair(frame(mode,j),*labels)):
            x=course[2*j+d]
            assert x["page"]==pair(original,*labels)[d][0] and text==x["query"] and x["task"]==k
            rows.append(dict(x,page=page,target=answers[k]))
    return rows+course[3456:]


def challenge(part):
    assert part in SETS
    if part!="longer":
        return base.challenge(part)
    r=random.Random(EXTRA)
    records=[]
    for j in range(48):
        labels=list(zip(*(r.sample(u,2) for u in NEW),strict=True))
        fmt=FURTHER[(5*j+3)%8]
        questions={k:ASK[(j//8+j)%4].format(x=base.CUES[v][j//8%3]) for v,k in enumerate(TASKS)}
        for d,(page,answers) in enumerate(pair(fmt,*labels)):
            records.append(dict(j=j,side=d,page=page,questions=questions,**answers))
    return records


def summary(cases):
    counts={}
    for k in TASKS:
        for reverse in (0,1):
            rows=[x for j,x in enumerate(cases[:3456]) if x["task"]==k and (j//8)%2==reverse]
            assert len(rows)==432
            counts[k,reverse]=Counter(w for x in rows for w in re.findall("[a-zA-Z]+",x["page"]))
    return counts


def seal():
    a,b=map(train,MODES)
    assert summary(a)==summary(b) and len(a)==len(b)==COUNT==4096
    assert len(set(frame("coupled",j) for j in range(1728)))==12
    assert len(set(frame("varied",j) for j in range(1728)))==108
    for x,y in zip(a,b,strict=True):
        assert {k:v for k,v in x.items() if k!="page"}=={k:v for k,v in y.items() if k!="page"}
        assert len(x["page"].split())==len(y["page"].split())
    validate(a)
    validate(b)
    test=challenge("longer")
    validate(test)
    assert len(set(x["page"] for x in test))==96
    seen=set(s.lower() for s in [*PEOPLE,*PLACES,*ITEMS,*TIMES,*base.NEWN,*base.NEWT,*base.NEWO,*base.NEWP])
    assert not seen&set(s.lower() for vs in NEW for s in vs)
    assert not {q for x in test for q in x["questions"].values()}&set(x["query"] for x in a)
    assert not set(frame(m,j) for m in MODES for j in range(1728))&set((*FURTHER,*base.UNFAMILIAR))
    assert not set(x["page"] for x in test)&{x["page"] for x in a+b}
    return signature([base.seal(),MODES,HOLD,SETS,signature(a),signature(b),signature(test)])

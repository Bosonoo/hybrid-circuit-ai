"""UNDERLINER. Relocate the same fillers during teaching, then exchange their roles at test."""
from pathlib import Path
import sys
import random
from functools import lru_cache
from collections import Counter
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underline_cases as old

ROUTES=("unchanged","within","across")
NEW=("novel","flip")
TESTS=(*old.PANELS,*NEW)
SALT=14973811
WORDS=tuple(a+b+c for a in ("tr","v","gr","sm","b","p","fl") for b in ("oa","ai","u","ee") for c in ("lin","pot","mek","gon"))
FRAMES=(
   "{n} worked as a {j} and owned a shiny {v}.",
   "Meet {n}, a {j} who brought a {v} to town.",
   "That {v} belongs to a {j} called {n}.",
   "The {j} called {n} put away their {v}.",
   "{n}, the village {j}, looked after the {v}.",
   "{n} makes a living as a {j}. She carries a {v}.",
   "A {j} we call {n} is holding a {v}.",
   "A {v} fell next to {n}, the only {j} in town.")
ASK=(
 "Which name did my request use?",
 "One word please. Which job was in my request?",
 "Tell me the item I mentioned in the request.",
 "Give the name you wrote in the story.",
 "Which job appeared in your draft?",
 "What was the item you used in your story?")


@lru_cache(None)
def choose():
    rng=random.Random(SALT)
    keep=set()
    for i in range(8):
        available=list(range(i,768,8))
        keep.update(rng.sample(available,len(available)//2))
    return keep


def inventory(r):
    words=old.terms(r["owner"]+" "+r["page"])
    return [[w for w in words if w in v] for v in old.WORDS[1:]]


def rename(r,swap):
    def line(t):
        return re.sub(r"[a-zA-Z]+",lambda m:swap.get(m.group(),m.group()),t)
    return dict(r,owner=line(r["owner"]),page=line(r["page"]),
                targets=[swap.get(t,t) for t in r["targets"]])


@lru_cache(None)
def lesson(mode):
    assert mode in ROUTES
    rows=old.build("learn")
    active=choose()
    new=[]
    for j in range(len(rows)//2):
        x,y=rows[2*j:2*j+2]
        if mode=="unchanged" or j not in active:
            new.extend((x,y))
            continue
        swap={}
        for a,b in zip(inventory(x),inventory(y),strict=True):
            assert len(a)==len(b) in (1,2)
            for m,n in zip(a,b,strict=True):
                assert m!=n
                swap.update({m:n,n:m})
        if mode=="across":
            swap={}
            for r in (x,y):
                for job,obj in zip(*inventory(r),strict=True):
                    swap.update({job:obj,obj:job})
        new.extend((rename(x,swap),rename(y,swap)))
    return new


@lru_cache(None)
def build(panel):
    if panel not in NEW:
        return old.build(panel)
    rows=[]
    rng=random.Random(SALT+1)
    for j in range(64):
        names=rng.sample(old.FRESH[0],2)
        w=rng.sample(WORDS,4)
        if panel=="flip":
            w=w[1::-1]+w[:1:-1]
        triples=[(names[d],*w[2*d:2*d+2]) for d in range(2)]
        frame=FRAMES[j%len(FRAMES)]
        for d in range(2):
            x,y=triples[d],triples[1-d]
            rows.append(dict(owner=old.render(frame,x),page=old.render(frame,y),
                            targets=list(x+y),asks=list(ASK),sham=1))
    return rows


def words(rows):
    heard=Counter()
    answers=Counter()
    for row in rows:
        heard.update(old.terms(" ".join((row["owner"],row["page"],*row["asks"]))))
        answers.update(row["targets"])
    return heard,answers


@lru_cache(None)
def lock():
    x=lesson("unchanged")
    assert len(choose())==384 and x==old.build("learn")
    info=words(x)
    assert not set(WORDS)&set(info[0])
    assert not set(ASK)&{q for r in x for q in r["asks"]}
    for mode in ROUTES[1:]:
        y=lesson(mode)
        assert info==words(y)
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            assert a["asks"]==b["asks"] and old.labels(a)==old.labels(b)
            assert (a==b)==(j//2 not in choose())
    for x,y in zip(build("novel"),build("flip"),strict=True):
        assert len(set(old.labels(x)))==6 and old.labels(x)==old.labels(y)
        assert x["asks"]==y["asks"]
        assert y["targets"]==[x["targets"][k] for k in (0,2,1,3,5,4)]
        assert len(old.terms(x["page"]))<=16
    return old.c.stamp([old.lock(),SALT,ROUTES,TESTS,sorted(choose()),
               [lesson(k) for k in ROUTES],[build(k) for k in NEW]])

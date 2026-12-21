"""REBOUND. The same initial 32 plus a new set with separate names, layouts and sampling."""
from pathlib import Path
from hashlib import sha256
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from tokenizers import Tokenizer
from haven_cases import material,EVENTS,COUNT,OBJECTS,sig
from parchment_cases import sheets,ALPHABET,fresh,bank,LESSONS

SEED=3907019
REPLAY=(1,13,20,35,50)
DEMO=(0,43)
PHASES=("intact","aside","change")
PROMPTS=("intact",*EVENTS)
VERSIONS=("difference","raw","second","shuffled")
BATCH=32
UPDATES=384
PHOTOS=LESSONS*len(PHASES)*2


def order(i):
    rng=random.Random(SEED+201*i)
    trace=[]
    for _ in range(UPDATES*BATCH//PHOTOS):
        cycle=list(range(PHOTOS))
        rng.shuffle(cycle)
        trace.extend(cycle)
    assert len(trace)==UPDATES*BATCH
    return trace


def assign(i):
    # Pair each earlier prediction with a different person. Hold event,
    # type of paper and earlier memory policy constant.
    a=list(range(PHOTOS))
    g=random.Random(SEED+419*i)
    for t in range(2):
        keep=[j for j in range(LESSONS) if chosen(j)==t]
        g.shuffle(keep)
        for j,r in zip(keep,keep[1:]+keep[:1],strict=True):
            for k in range(6):
                a[j*6+k]=r*6+k
    assert sorted(a)==list(range(PHOTOS)) and all(u!=v for u,v in enumerate(a))
    return a


def chosen(j):
    return (j//4+j//8+j)%2


def decks(h):
    p=h/"v2books"/"edition1"/"alphabet.json"
    assert sha256(p.read_bytes()).hexdigest()==ALPHABET
    src=material(h)
    drills,old,seal=sheets(h)
    prior,phrase=src[2:4]
    seen={r["hero"] for v in old.values() for r in v}|{r["hero"] for r in drills+prior}
    names=bank(fresh(243000)[240000:],Tokenizer.from_file(str(p)),COUNT)
    assert not seen.intersection(names) and len(set(names))==COUNT
    extra=[]
    requests=[]
    for j,row in enumerate(prior):
        def copied(s):
            return s.replace(row["hero"],names[j]).replace(row["changed"],names[j^16]) if type(s)==str else s
        x={k:copied(v) for k,v in row.items()}
        x["salt"]=SEED
        assert x["hero"]==names[j] and x["changed"]==names[j^16]
        q={k:copied(s) for k,s in phrase[j].items()}
        for key in ("aside","change","suggest","replace"):
            assert names[j^16] in q[key]
        assert max(len(s) for s in list(q.values())+[x["write"],x["check"]])<=68
        extra.append(x)
        requests.append(q)
    study=dict(lesson=sig(drills),basis=seal,prior=sig(src[-1]),earlier=sig([prior,phrase]),
         fresh=sig([extra,requests]),plan=sig([order(i) for i in (1,2,3)]),
         shuffle=sig([assign(i) for i in (1,2,3)]),kinds=sig([VERSIONS,REPLAY,DEMO,PHASES,PROMPTS]),
         source=sig([chosen(j) for j in range(LESSONS)]))
    assert sum(chosen(j) for j in range(LESSONS))==32
    return drills,prior+extra,phrase+requests,src,study


if __name__=="__main__":
    d=decks(Path(sys.argv[1]))
    print(sig(d[-1]),len(d[0]),len(d[1]))

"""SWIVEL. Same words and introductions. Exchange who said which quote during practice."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stencil_cases as prior
from stencil_cases import (pin,words,DESIGN,KEYS,VIEWS,KINDS,option,line,inventory,ensure,LINKS,PAIRS)

TRAIN=("move","voice")
ARMS=("choice",*TRAIN)
FAMILIES=("seen","scope","expression")
FRAMES=(
    ("The message in the play was","The message I mean now is"),
    ("The captain would tell you to","My instructions for you are"),
    ("I used to require","My latest decision is"),
    ("A child in the book asks for","What I ask of you is"),
    ("I took back this order","I am giving this order"),
    ("My abandoned choice was","The choice I stand by is"))
OPEN=(
   "Who took the bicycle to the river?",
   "Write a story about a broken wheel.",
   "Which house belongs to the carpenter?",
   "Tell me what is in that red box.")
PAIRED=((LINKS[0],PAIRS[0]),(LINKS[1],PAIRS[1]))
NOVEL=(("opt for {0} instead of {1}",PAIRS[1]),
       ("leave out {1} and take {0}",PAIRS[1]))
PANELS=(*prior.PANELS,"solo","swivel")
CROSS=tuple(product(range(6),VIEWS,KINDS))


def exchanged(spec,agree,live,a):
    opening,frame,(u,v),(p,q),order,comma=spec
    active=lambda y:option(LINKS[u],PAIRS[v],y)
    other=lambda y:option(LINKS[p],PAIRS[q],y)
    rival=live if agree else 1-live
    if a=="choice":return line(opening,frame,active(live),other(rival),order,comma)
    if a=="move":return line(opening,frame,active(live),other(rival),1-order,comma)
    assert a=="voice"
    return line(opening,frame,other(live),active(rival),1-order,comma)


@lru_cache(None)
def batch(i,k,a):
    group=prior.schedule(i)[k]
    return tuple((exchanged(s,agree,y,a),y)for agree in (True,False)for s in group for y in (0,1))


def practice(i,a):
    return [q for k in range(128)for q,_ in batch(i,k,a)]


@lru_cache(None)
def block(n):
    f,suffix,match=CROSS[n]
    out=[]
    for j,m,t in DESIGN:
        frame=(prior.INTRO if m==0 else FRAMES)[f]
        assignment=NOVEL if m==2 else PAIRED
        out.append([line(OPEN[j],frame,option(*assignment[t],y),
                         option(*assignment[1-t],y^int(match=="conflict")),order,suffix=="comma")
                    for order,y in product((0,1),repeat=2)])
    return out


def prompts(p):
    assert p in PANELS
    if p=="swivel":return [q for n in range(24)for g in block(n)for q in g]
    return prior.solo() if p=="solo" else prior.lines(p)


def quotes(s):
    z=s.split('"')
    assert len(z)==5
    return tuple(q.rstrip(".,") for q in z[1::2])


@lru_cache(3)
def audit(i):
    parent=prior.audit(i)
    examples={a:practice(i,a)for a in ARMS}
    for k in range(128):
        assert batch(i,k,"choice")==prior.batch(i,k)
        for a in TRAIN:
            q=batch(i,k,a)
            assert [y for _,y in q]==[0,1]*8
            for j,(s,y)in enumerate(q):
                first=batch(i,k,"choice")[j][0]
                origin=j if a=="move" or j<8 else j^1
                twin=batch(i,k,"choice")[origin][0]
                assert Counter(words(s))==Counter(words(first)) and s!=first
                assert quotes(s)==quotes(twin)[::-1 if a=="move"else 1]
                assert (origin==j)==(a=="move"or j<8)
                ensure(s)
    for a,corpus in examples.items():
        assert len(corpus)==2048 and len(set(corpus))==2048
        if a!="choice":
            # Cross-arm training overlap is recorded. It is distinct from held-set leakage.
            expected=8 if i==1 and a=="voice" else 0
            assert len(set(corpus)&set(examples["choice"]))==expected
    earlier=[s for b in prior.old.base.teaching(i)for s,_ in b]
    taught=earlier+sum(examples.values(),[])
    unique={words(q)for q in taught}
    messages=prompts("swivel")
    assert len(messages)==len(set(messages))==2304
    assert not unique.intersection(words(s)for s in messages)
    assert all(s.lower()not in t.lower()for s in OPEN+tuple(q for pair in FRAMES for q in pair)for t in taught)
    known={q.rstrip(".,")for line_ in taught for q in line_.split('"')[1::2]}
    for spec in PAIRED:
        assert all(option(*spec,y)in known for y in (0,1))
    for spec in NOVEL:
        assert all(option(*spec,y)not in known for y in (0,1))
    for q in messages:ensure(q)
    prior_tests={words(s) for p in PANELS[:-1] for s in prompts(p)}
    assert not prior_tests.intersection(words(q)for q in taught)
    assert not prior_tests.intersection(words(q)for q in messages)
    for n in range(24):
        for g in block(n):
            assert len({tuple(sorted(words(q)))for q in g})==1
    return dict(seed=i,original=pin(parent),practice={a:inventory(c)for a,c in examples.items()},
            distinct={a:len(set(c+examples["choice"]))for a,c in examples.items()},
            trials=inventory(messages),lectures=pin(prior.schedule(i)),words=pin([[len(words(q))for q in examples[a]]for a in ARMS]))


if __name__=="__main__":
    for i in (1,2,3):print(i,pin(audit(i)),audit(i)["trials"])

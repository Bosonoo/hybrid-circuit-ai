"""FOLIOEDGE. Contrast words round the same initial name, at fixed input scale."""
from pathlib import Path
import sys
import hashlib
import itertools
import re
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_cases as prev

BASE=486561
N=96
PANELS=tuple(itertools.product(range(2),repeat=5))
CAPS=(1,3,16)
MATCH=re.compile(r"[A-Za-z]+")


def deck():
    rng=np.random.default_rng(BASE)
    p=prev.prior
    unavailable=set(s.lower() for s in (*prev.EXTRA,*p.NAMES,*p.orig.NAMES,*p.orig.FRESH,*p.prev.WORDS,*p.prev.old.WORDS))
    out=[]
    while len(out)<3*N:
        w="".join(str(rng.choice(list(s))) for s in itertools.islice(itertools.cycle(
                   ("bcdfghjklmnpqrstvwxyz","aeiou")),int(rng.integers(3,9))))
        if w not in unavailable:
            out.append(w.capitalize())
            unavailable.add(w)
    return list(zip(out[::3],out[1::3],out[2::3],strict=True))


def frame(name,other,panel):
    style,comma,longer,compete,moved=panel
    second=other if compete else "someone"
    intro=("the young tailor met ","a village smith saw ")[style]
    first=("At dusk " if moved else "")+name+("," if comma else "")+" "+intro+second
    view=first+(" by the lake before walking towards the edge of town" if longer else "")+"."
    assert len(MATCH.findall(view)) in (6,8,16,18) and name==MATCH.findall(view)[2*moved]
    return view


def crop(page,cap):
    assert cap in CAPS
    words=list(MATCH.finditer(page))
    if len(words)<=cap:
        return page
    return page[:words[cap].start()].rstrip()


def lock():
    cases=[(p,frame(a,c,p),frame(b,c,p)) for p in PANELS for a,b,c in deck()]
    assert len(cases)==N*32
    assert all(len(x)<=288 and len(y)<=288 for p,x,y in cases)
    return hashlib.sha256(repr((BASE,N,PANELS,cases,CAPS)).encode()).hexdigest()

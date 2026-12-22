"""NEARLINE. Independent text-only training and evaluation of the page contact."""
from pathlib import Path
from functools import lru_cache
import itertools
import sys
import re
import hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import folioedge_cases as first
from pagecall_cases import prior as old

SALT=6064155
SIZE=4096
UPDATES=600
BATCH=64
RATE=.03
CLIP=1.
PAIRS=96
POSITIONS=(0,1,2,3,4)
TEST=(*POSITIONS,6)
TRAIN=(
 ("",),
 ("Soon ","Once ","Here ","Yesterday ","Then ","Now ","Sometimes "),
 ("That morning ","Back home ","One day ","Each afternoon ","Some years "),
 ("In the summer ","With a smile ","On the day ","When spring came "),
 ("Back at the house ","At the market today ","In a different country ","Under the old roof "))
ROLES=("the butcher","a tiny dancer","the baker","an actor","a writer","the wizard",
       "the strong smith","the tired weaver","a curious painter","the family doctor",
       "the little sister","the cook","a bold rider","the brave soldier")
VERSE=("walked with","stayed near","passed","sent a letter to","told","missed","looked for","faced","liked")
TAIL=(""," for a long time"," by the edge of the water"," with two bright green bags",
      " in the dark and quiet garden of a house by the river"," after crossing the road in the evening")
PREF=(
 ("",),("Later ","Recently ","Suddenly "),("Last night ","At noon ","All along "),
 ("With the dawn ","After the storm ","On the hill "),
 ("During a short trip ","Out on the beach ","On a clear night "),
 (),("While the rest of us slept ","Beyond the road through the trees ","As the band began to play "))
HELD=("a watchmaker","the youngest merchant","the orchard keeper","a nervous surgeon")
NEXT=("spoke with","introduced","called to","spotted")
END=(" near a station at the end of the road."," behind a tall red fence.",".")


def pick(g,x):
    return x[int(g.integers(len(x)))]


@lru_cache(None)
def practice(i):
    g=np.random.default_rng(SALT+i*2003)
    lines=[]
    for j in range(SIZE):
        a,b=(old.NAMES[t] for t in g.choice(480,2,replace=False))
        start=pick(g,TRAIN[0 if j%2==0 else int(g.integers(1,5))])
        punctuation=pick(g,(", "," "))
        r=pick(g,ROLES)
        v=pick(g,VERSE)
        tail=pick(g,TAIL)
        other=b if g.integers(4) else "somebody"
        s=start+a+punctuation+(r+" " if g.integers(4) else "")+v+" "+other+tail+"."
        lines.append((s,a))
    return tuple(lines)


@lru_cache(None)
def names():
    g=np.random.default_rng(SALT+203)
    p=first.prev
    avoid=set(x.lower() for x in (*old.NAMES,*old.orig.NAMES,*old.orig.FRESH,*p.EXTRA,
                    *old.prev.WORDS,*old.prev.old.WORDS,*itertools.chain.from_iterable(first.deck())))
    seq=[]
    while len(seq)<3*PAIRS:
        s="".join(pick(g,k) for k in itertools.islice(itertools.cycle((
          "bcdfghjklmnpqrstvwxyz","aeiou")),int(g.integers(3,11))))
        if s not in avoid:
            seq.append(s.capitalize())
            avoid.add(s)
    return tuple(zip(seq[::3],seq[1::3],seq[2::3],strict=True))


def new(k):
    g=np.random.default_rng(SALT+101+k)
    lines=[]
    for j,(a,b,c) in enumerate(names()):
        head=pick(g,PREF[k])
        role=pick(g,HELD)
        tail=(", " if j%2 else " ")+role+" "+pick(g,NEXT)+" "+c+pick(g,END)
        lines.extend(((head+a+tail,a),(head+b+tail,b)))
    return lines


def opening(panel):
    return [(first.frame(t,c,panel),t) for a,b,c in first.deck() for t in (a,b)]


@lru_cache(None)
def lock():
    assert len(PREF)==7
    unseen=set(itertools.chain.from_iterable(names()))
    assert len(unseen)==3*PAIRS and not unseen.intersection(old.NAMES)
    for k in TEST:
        rows=new(k)
        assert len(rows)==2*PAIRS
        for j,(s,w) in enumerate(rows):
            assert first.MATCH.findall(s)[k]==w
            assert s.replace(w,"#")==rows[j^1][0].replace(rows[j^1][1],"#")
            assert 1<len(first.MATCH.findall(s))<=24
    tr=[]
    for i in (1,2,3):
        rows=practice(i)
        assert all(w in old.NAMES[:480] and w in first.MATCH.findall(s)[:5] for s,w in rows)
        tr.append(hashlib.sha256(repr(rows).encode()).hexdigest())
    assert first.N==PAIRS and all(q not in unseen for q in old.NAMES)
    return hashlib.sha256(repr((SALT,SIZE,UPDATES,BATCH,RATE,CLIP,tr,
                  [new(k) for k in TEST],first.lock(),old.check())).encode()).hexdigest()

"""NEARLINER. No new practice or developer pages. Blind pages and stress tests."""
from pathlib import Path
from functools import lru_cache
import sys
import hashlib
import itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nearline_cases as prior
from nearline_cases import (SALT,SIZE,CLIP,UPDATES,BATCH,RATE,first,old,practice,
                            PAIRS,opening,TEST,new,pick)
FRESH=(*TEST,8)
HEAD={
 0:("",),1:("Today ","Eventually ","Gradually "),
 2:("That evening ","Before midnight ","Sometime later "),
 3:("Through the mist ","In the woods ","Outside the camp "),
 4:("At the next station ","Just around the bend ","Outside a wooden shed "),
 6:("After many hours on the trail ","On a night without a moon ","In the land across the bay "),
 8:("As the wind swept over the empty harbour ",
    "Long before the last light of the day ","Where the broken bridge met the old road ")}
DESC=("the florist","a courier","a retired diver","the seamstress","a lock keeper")
PAST=("watched","greeted","met","visited","questioned","embraced")
REST=(" in secret."," with a smile."," under an awning."," for years."," at dusk.")
STRESS={"caps":("Early That Day ","Among The Oaks "),
        "place":("Working in Bristol ","Back from Boston "),
        "lower":("early that day ","among the oaks "),
        "bare":("Early that day ","Among the oaks ")}


@lru_cache(None)
def identities():
    g=np.random.default_rng(940011)
    avoid={a.lower() for a in itertools.chain(old.NAMES,old.orig.NAMES,old.orig.FRESH,
          first.prev.EXTRA,old.prev.WORDS,old.prev.old.WORDS,
          itertools.chain.from_iterable(first.deck()),itertools.chain.from_iterable(prior.names()))}
    seq=[]
    while len(seq)<3*PAIRS:
        k=int(g.integers(3,11))
        v="".join(pick(g,"aeiou" if j%2 else "bcdfghjklmnpqrstvwxyz") for j in range(k))
        if v not in avoid:
            seq.append(v.capitalize())
            avoid.add(v)
    return tuple(zip(seq[::3],seq[1::3],seq[2::3],strict=True))


def trial(key):
    stress=key in STRESS
    g=np.random.default_rng(245901+(3 if stress else key))
    phrases=STRESS[key] if stress else HEAD[key]
    rows=[]
    for j,(a,b,c) in enumerate(identities()):
        head=pick(g,phrases)
        tail=(" " if key=="bare" or j%2 else ", ")+pick(g,DESC)+" "+pick(g,PAST)+" "+c+pick(g,REST)
        rows.extend(((head+a+tail,a),(head+b+tail,b)))
    return rows


@lru_cache(None)
def lock():
    columns=[]
    for k in (*FRESH,*STRESS):
        rows=trial(k)
        assert len(rows)==2*PAIRS
        for j,(s,w) in enumerate(rows):
            words=first.MATCH.findall(s)
            assert words[3 if k in STRESS else k]==w
            assert s.replace(w,"#")==rows[j^1][0].replace(rows[j^1][1],"#")
            assert identities()[j//2][2] in words[:16]
        columns.append((k,rows))
    assert len(set(itertools.chain.from_iterable(identities())))==3*PAIRS
    return hashlib.sha256(repr((prior.lock(),columns)).encode()).hexdigest()

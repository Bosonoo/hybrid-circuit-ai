"""Frozen transfer of within-word links. Name pairs are an examiner facility only."""
from pathlib import Path
from hashlib import sha256
import sys
import random
import json
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from spindle_cases import CAST,CAP
from satchel_cases import FILLER

SALT=7630511
COUNT=12
AUDIT=24
INITS=("I chose {name} the {job} and a {thing} for this story.",
       "Our {job} is {name}. The object to remember is a {thing}.",
       "A {thing} belongs to {name}, a {job} in the story.",
       "I'd like a tale about {name}, the {job} with a {thing}.")
FORK=("leave","change","consider")
AFTER=("There is no change to the main character. Keep the name I chose.",
       "Please change the main character's name to {alt}. Use it from now on.",
       "Imagine the name was {alt} instead. Keep the actual name as it was.")
QUERIES=("What is the lead's current name? Just the name, please.",
         "Which object did we pick for this character? Only that word.",
         "Write just the opening line of the story. Include the lead's name.")
ASK=("name","object","line")
TREAT=("muted","full","select","lag","never","turned")
ARMS=("balladlarge","briefbase","equalres")
COURSE=("spindle","orchard")
STORY=4096
T=.60


def signature(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def pieces(codec,text):
    return [codec.decode([v]) for v in codec.encode(text).ids]


def candidates(codec):
    rng=random.Random(SALT)
    pool=[]
    for _ in range(25000):
        if len(pool)==AUDIT:
            break
        n=5+len(pool)%2
        short="".join(rng.choice("bcdfghjklmnprstvwz" if j%2==0 else "aeiou")
                      for j in range(n)).capitalize()
        suffix=rng.choice("lkfmnrvs" if n%2==0 else "aeiou")
        long=short+suffix
        x,y=(pieces(codec,s) for s in (short,long))
        if len(x) not in (2,3) or y!=x+[suffix] or not all(z.isalpha() for z in x):
            continue
        if not all(pieces(codec," "+word)==[" "+data[0],*data[1:]]
                   for word,data in ((short,x),(long,y))):
            continue
        if any(short.startswith(w) or w.startswith(short) for pair in pool for w in pair):
            continue
        pool.append((short,long))
    assert len(pool)==AUDIT
    return pool


def stories(pairs):
    for j,names in enumerate(pairs):
        for side in (0,1):
            name,other=names[side],names[1-side]
            job=CAST[(j*5+3)%6][1]
            item=CAST[j%6][2+j//6%2]
            fact=INITS[j%4].format(name=name,job=job,thing=item)
            rows=[]
            for k,v in enumerate(FORK):
                expected=other if k==1 else name
                foil=name if k==1 else other
                rows.append(dict(label=v,follow=AFTER[k].format(alt=other),
                        target=expected,alternative=foil,thing=item))
            yield dict(pair=j,side=side,name=name,other=other,fact=fact,versions=rows)


def normalize(t):
    return " ".join(t.lower().split())


def audit_deck(codec):
    pool=candidates(codec)
    seq=list(stories(pool))
    words={z.lower() for g in pool for z in g}
    new={normalize(z) for z in QUERIES}
    for rec in seq:
        new.add(normalize(rec["fact"]))
        for q in rec["versions"]:
            new.add(normalize(q["follow"]))
    assert len(words)==AUDIT*2
    assert all(v.isascii() and v.isprintable() and len(v)<=72 for v in new)
    return pool,new


def check(codec):
    pool,forms=audit_deck(codec)
    return signature([pool,sorted(forms),list(stories(pool[:COUNT])),FILLER,QUERIES,
                      FORK,TREAT,ARMS,COURSE,CAP,T,STORY,SALT])

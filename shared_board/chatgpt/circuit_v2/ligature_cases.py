"""Two contact-matched ends on a common beginning. No lexicon for the actor."""
from hashlib import sha256
import json

from satchel_cases import FRAMES,KEYS,CAP,COMMON,FILLER,QUESTIONS,plan
from spindle_cases import lock as spindle,CAST,TYPES

PAIRS=(("Marvo","kz"),("Kelvu","vf"),("Zumay","nr"),("Lorve","mb"),("Yodre","zk"),
       ("Frale","bv"),("Voru","kf"),("Liru","zv"),("Halse","lm"),("Belvu","fz"),
       ("Valroy","dt"),("Kazri","lk"))
NAMES=tuple(x+y for x,ends in PAIRS for y in ends)
VARIATIONS=(
    "The character goes by {name}. The {object} belongs to this {job}.",
    "A {job}, a lost {object}. I want the lead to be called {name}.",
    "Let me set the scene. A {job} finds a {object}. That person's name is {name}.",
    "Here's the cast so far. Just {name}, a {job} with a {object}.",
    "Picture a {job} polishing a {object}. We'll use the name {name}.",
    "The part of the {job} with a {object} goes to {name}.")
OLD=("original","fresh")
NEW=("close","other")
PANELS=tuple((deck,k) for deck in OLD for k in KEYS)+tuple((deck,"name") for deck in NEW)
CONDS=COMMON[:4]
CHECKS=(*TYPES,"gave","took","either","total")
ARMS=("bareballadlarge","onceballadlarge","barebriefbase","bareequalres")
POOL="1f9474aa48afb557ca6b7a0dd321c483c50d039bc28cdb3c5e3549a461af8f6a"


def invented(deck):
    n=NEW.index(deck)
    rows=[]
    for i,mask in enumerate((FRAMES,VARIATIONS)[n]):
        job=CAST[(i+4)%6][1]
        item=CAST[i][2]
        for s in (0,1):
            v=NAMES[n*12+2*i+s]
            word=mask.format(name=v,job=job,object=item)
            rows.append(dict(pair=i,side=s,text=word,expected=v))
    return rows


def inspect(codec):
    assert len(set(NAMES))==24
    compiled=[]
    for stem,ends in PAIRS:
        for space in (""," "):
            rows=[tuple(codec.decode([x]) for x in codec.encode(space+stem+c).ids) for c in ends]
            a,b=rows
            assert len(a)==len(b)>=3 and a[:-1]==b[:-1] and a[-1]+b[-1]==ends
            assert all((space+stem+c)=="".join(row) for row,c in zip(rows,ends,strict=True))
            assert all(x.lstrip(" ").isalpha() for row in rows for x in row)
            if space:
                assert [[x.strip() for x in z] for z in compiled[-1]]==[[x.strip() for x in z] for z in rows]
            compiled.append(rows)
    for deck in NEW:
        for row in invented(deck):
            lead=codec.encode(" "+row["expected"]).ids
            whole=codec.encode(row["text"]).ids
            assert any(whole[i:i+len(lead)]==lead for i in range(len(whole)))
    return sha256(json.dumps(compiled).encode()).hexdigest()


def lock():
    evidence=[POOL,spindle(),[plan(k) for k in KEYS],[invented(d) for d in NEW],
              PANELS,CONDS,CHECKS,ARMS,CAP,QUESTIONS,FILLER]
    return sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest()

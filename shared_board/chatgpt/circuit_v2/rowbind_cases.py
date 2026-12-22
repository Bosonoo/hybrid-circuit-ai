"""ROWBIND. Counterbalanced practice comes unchanged from VERSOR. New split is exam only."""
from pathlib import Path
import sys
import random
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import versor_cases as prior
import bookrackr_cases as books
from versor_cases import v,practice
from verso_cases import signature

ARMS=("reference","target","rotate")
STUDY=("earlier","new","outside")
SEED=6353201
REVERSAL=1374373
FLOOR=1.e-8
SCALE=1.
FRAMES=(
 "{n} worked as a {j} and carried the {o}.",
 "The {o} was found by {n}, the {j}.",
 "{n} was a {j}. Yesterday the {o} was found by {n}.",
 "The {o} belonged to {n}. That was the {j}.",
 "A {j} called {n} had the {o}.",
 "Once a {j} named {n} carried the {o}.",
 "{n} picked up the {o}. At work {n} was a {j}.",
 "{n} found the {o} while working as the {j}.")
FRESH={
    "job":("Which job was mentioned in that line?", "Give me that person's job alone.",
           "I want the occupation in one word.", "In the tale, what job did they have?"),
    "object":("Which item was mentioned in that line?", "Give me the object alone.",
           "I want the item in one word.", "In the tale, what object did they have?"),
    "name":("What was the name in that account?", "Give me their name in one word.",
           "Just the name of the person, please.", "In the tale, what was their name?"),
    "line":("Write one more sentence with the name first.",
           "Start a fresh sentence about that character with their name.",
           "Another line, starting with their name, please.",
           "Give me the next sentence. Start with the name of the character.")}


def suites():
    known=prior.challenges()
    avoid=set(x.lower() for x in [*v.NAMES,*v.JOBS,*v.ITEMS,*sum(v.EXTRA,())])
    for pages in [*known.values(),*books.content()]:
        for p in pages:
            avoid.update(p[k].lower() for k in ("name","job","object"))
    rng=random.Random(SEED)
    def fresh():
        while True:
            name="".join(rng.choice("aeiou" if n%2 else "bdfghklmnprstvz") for n in range(5))
            if name not in avoid:
                avoid.add(name)
                return name
    rows=[]
    for j in range(24):
        x,y,n=fresh(),fresh(),fresh().title()
        for side in (0,1):
            job,item=(x,y) if not side else (y,x)
            page=FRAMES[j%8].format(n=n,j=job,o=item)
            rows.append(dict(j=j,side=side,name=n,line=n,job=job,object=item,page=page,
                      questions={k:FRESH[k][(j+j//8)%4] for k in v.ROLES}))
    return dict(**known,outside=rows)


def lock():
    assert not set(FRAMES)&set(v.LAYOUT+v.SCENES+prior.STYLE)
    assert len(FRAMES)==len(set(FRAMES))==8
    known=set(sum(prior.FRESH.values(),())+sum(v.ASK.values(),())+sum(v.NEW.values(),()))
    panel=suites()
    assert not set(sum(FRESH.values(),()))&known
    assert tuple(panel)==STUDY
    for a,b in zip(panel["outside"][::2],panel["outside"][1::2],strict=True):
        assert a["job"]==b["object"]!=a["object"]==b["job"]
        assert a["name"]==b["name"] and a["questions"]==b["questions"]
        assert sorted(re.findall("[A-Za-z]+",a["page"]))==sorted(re.findall("[A-Za-z]+",b["page"]))
    return signature([prior.lock(),books.lock(),ARMS,STUDY,SEED,REVERSAL,FLOOR,SCALE,panel,[16,4,2]])


def verdict(marks):
    out=[]
    for deck in STUDY:
        a,b,c=(marks[deck][k] for k in ARMS)
        gain=b["decks"]-a["decks"]
        specific=b["decks"]-c["decks"]
        lost=a["names"]-b["names"]
        out.append(dict(suite=deck,base=a["decks"],new=b["decks"],sham=c["decks"],
            gain=gain,extra=specific,missing=lost,
            passed=int(b["decks"]>=16 and min(gain,specific)>=4 and lost<=2)))
    return out

"""Visible messages. The actor receives none of the fields in these records."""
from pathlib import Path
import sys
import itertools
import random
from hashlib import sha256
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frieze_art import TRAVEL,PLACES
from frieze_deck import exams,paper

SALT=6542377
ACT=("Draw","Sketch","Show","Illustrate")
BLOCK=("Don't draw","Don't sketch","Don't show","Don't illustrate")
PRACTICE=(
 "{v} the {s} at the {a}, the {b}, then the {c}.",
 "{v} a {s} going from {a} to {b} to {c}.",
 "{v} the {s}. First {a}, then {b}, finally {c}.",
 "{v} a {s} visiting {a}, {b} and {c}.",
 "{v} a {s}. Stops: {a}, {b}, {c}.",
 "{v} this trip: {s} at {a}, then {b}, then {c}.",
 "{v} my {s} at {a}, {b}, then {c}.",
 "{v} one {s}: {a} to {b} to {c}.")
FRESH=(
 "{v} a {s}. First the {a}, then the {b}, then the {c}.",
 "{v} the trip of a {s}: {a}, {b}, {c}.",
 "{v} a {s} on the way from {a} to {b} to {c}.",
 "{v} this {s} visiting the {a}, {b} and {c}.",
 "{v} my {s}. Start at {a}, pass {b}, end at {c}.",
 "{v} a {s} at {a}, then at {b}, then at {c}.",
 "{v} a trip for the {s}. Stops: {a}, {b}, {c}.",
 "{v} this {s}: first {a}, next {b}, last {c}.")
BACK=(
 "{v} a {s}. Last {c}, middle {b}, first {a}.",
 "{v} the {s}. It ends at {c}, via {b}, from {a}.",
 "{v} the {s}. Stops in reverse: {c}, {b}, {a}.",
 "{v} a {s}. Final {c}, second {b}, starting {a}.")
PANEL=("known","fresh","reverse")


def fill(pattern,actor,order,verb):
    a,b,c=(PLACES[j] for j in order)
    msg=pattern.format(v=verb,s=TRAVEL[actor],a=a,b=b,c=c)
    assert len(msg)<=72 and msg.isascii()
    return msg


def examples(view):
    assert view in PANEL
    templates=dict(zip(PANEL,(PRACTICE,FRESH,BACK)))[view]
    for d in exams():
        i=d["index"]
        j=i//2
        choice=(j+j//4)%4
        for draw in (True,False):
            text=fill(templates[j%len(templates)],d["traveller"],d["order"],
                      (ACT if draw else BLOCK)[choice])
            yield dict(d,prompt=text,intent=int(draw),face=j%2,view=view)


def training(i):
    rng=random.Random(SALT+i)
    reserved={d["order"] for d in exams()}
    routes=[p for p in itertools.permutations(range(6),3) if p not in reserved]
    assert len(routes)%2==0 and all(p[::-1] in routes for p in routes)
    for j in range(1536):
        k=j%6
        org=rng.choice(routes)
        draw=j//6%4!=0
        p=fill(rng.choice(PRACTICE),k,org,rng.choice(ACT if draw else BLOCK))
        yield dict(index=j,traveller=k,order=org,prompt=p,face=rng.randrange(2),
                   intent=int(draw),layout=paper(1500+j),view="learn")


def sign(o):
    return sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()


def audit():
    tests={v:list(examples(v)) for v in PANEL}
    all_tests=[q for p in tests.values() for q in p]
    words={d["prompt"] for d in all_tests}
    positions={d["order"] for d in all_tests}
    for v,x in tests.items():
        assert len(x)==len({r["prompt"] for r in x})==96
        for k in range(0,96,4):
            a,b,c,d=x[k:k+4]
            assert a["layout"]==b["layout"]==c["layout"]==d["layout"]
            assert a["traveller"]==c["traveller"] and a["order"]==c["order"][::-1]
            assert sorted(a["prompt"])==sorted(c["prompt"])
    assert len(words)==288
    training_sets=[]
    for i in (1,2,3):
        t=list(training(i))
        assert sum(x["intent"] for x in t)==1152 and len(t)==1536
        assert all(x["order"] not in positions and x["prompt"] not in words for x in t)
        unique={x["prompt"] for x in t}
        training_sets.append(dict(seed=i,n=len(t),names=len(unique),characters=sum(len(x["prompt"]) for x in t),
                                  courses=len({x["order"] for x in t}),sha=sign(t)))
    return dict(reserved=len(positions),tests=sign(tests),rows=training_sets)


if __name__=="__main__":
    info=audit()
    print(sign(info),info)

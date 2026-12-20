"""FERRY held cases. Scoring roles and labels are separate from the policy state."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature
from dovetail_cases import deck,TASKS,EPISODES,SINGLE,lock,FRESH
from dovetail_sense import LOCK

SEED=7597991
LIMIT=1200
REST=12
TURN=10
CANCEL=4
SCENES=("plain","both","delay","earlier","writer","opposed","copy")
ROLE=SCENES[:4]
VARIANTS=("normal","rotate","exchange","shift","twice","missing","cancel")
REFUSE=("twice","missing","cancel")
PAIR=("normal","rotate")
APPS=("Write","Chat")
INDEX=tuple(j*4+(j%4) for j in range(12))
EARLY=(0,5,11,14,18,29,33,40,42,51,56,63)
SINGLE_PAIRS=tuple(8*j+(j//3)%2*3 for j in range(12))


@lru_cache(maxsize=None)
def texts(panel):
    return deck(panel)


def take(panel):
    if panel in ROLE:
        groups=EARLY if panel=="earlier" else INDEX
        return [6*j+i for j in groups for i in range(6)]
    if panel=="writer":
        return list(range(16))
    if panel=="opposed":
        return [2*j+c for j in SINGLE_PAIRS for c in (0,1)]
    assert panel=="copy"
    return list(INDEX)+[j+48 for j in INDEX]


def task(panel,j):
    return texts(panel)[j]


def group(panel,j):
    if panel in ROLE:
        return j//6
    return j//{"copy":1,"writer":4,"opposed":2}[panel]


def goal(panel,j,variant):
    r=task(panel,j)
    if variant=="exchange":
        return task(panel,(j//6)*6+(j%6+3)%6)
    return r


def options(panel,j):
    yield from PAIR
    if panel!="plain":
        return
    yield "exchange"
    if task(panel,j)["task"]==4:
        yield from ("shift","twice","missing")
    yield "cancel"


def names(panel,j):
    if panel in ROLE:
        start=j//6*6
        return tuple(task(panel,start+g)["answer"] for g in range(3))
    base=3*group(panel,j)%len(FRESH)
    return tuple(x.lower() for x in FRESH[base:base+3])


def layout(panel,j,variant):
    g=group(panel,j)
    value=SEED+1009*g+SCENES.index(panel)*1000099
    settings=random.Random(value+158)
    slots=list(range(5))
    settings.shuffle(slots)
    if variant=="rotate":
        slots=slots[2:]+slots[:2]
    labels=list((*APPS,*names(panel,j)))
    if variant in ("twice","missing"):
        name=task(panel,j)["answer"]
        old=labels.index(name)
        alt=2+(old-2+1)%3
        if variant=="twice":
            labels[alt]=name
        else:
            labels[old]=labels[alt]
    centers=tuple(88+156*z+settings.randint(-9,9) for z in range(5))
    case=dict(scene=value,face=(g+SCENES.index(panel))%2,
              drop=True,delay=16*((g//2)%2),scatter=True,cancel=False,phrase="")
    return dict(case=case,caps=tuple(labels[k] for k in slots),centers=centers,
                flip=variant=="rotate",shift=variant=="shift",cancel=variant=="cancel")


def audit():
    assert lock()==LOCK
    listing=[]
    totals=Counter()
    for panel in SCENES:
        chosen=take(panel)
        assert len(chosen)==len(set(chosen))
        for j in chosen:
            q=task(panel,j)
            for v in options(panel,j):
                info=layout(panel,j,v)
                g=goal(panel,j,v)
                a=g["answer"]
                assert len(info["caps"])==5 and max(map(len,info["caps"]))<=6
                if panel in ROLE:
                    if v not in ("twice","missing"):
                        assert info==layout(panel,(j//6)*6,v)
                    if q["task"]==4:
                        assert info["caps"].count(a)=={"twice":2,"missing":0}.get(v,1)
                listing.append((panel,j,v,info,q["texts"],g["task"],a))
                totals[v]+=1
            one=layout(panel,j,"normal")
            two=layout(panel,j,"rotate")
            assert all(a!=b for a,b in zip(one["caps"],two["caps"],strict=True))
            assert one["case"]==two["case"] and not one["flip"] and two["flip"]
    return dict(deck=signature(listing),base=LOCK,salt=SEED,points=dict(totals),
        total=len(listing),limit=LIMIT,rest=REST,shift=TURN,cancel=CANCEL)


if __name__=="__main__":
    print(audit())
    for p in SCENES:
        print(p,len(take(p)),Counter((task(p,j)["task"],layout(p,j,"normal")["case"]["delay"])
              for j in take(p)))

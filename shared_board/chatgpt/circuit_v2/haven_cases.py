"""HAVEN. The training lesson and evaluator live outside the transition."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))

from sidetrack_cases import material as held,OBJECTS,GAP,COUNT
from parchment_cases import (sheets,ASIDE,UPDATE,sig)


SALT=6142273
BATCH=32
STEPS=256
REPEAT=STEPS*BATCH//1024
VERSIONS=("learned","shuffled")
ACTIONS=("ordinary","always",*VERSIONS)
EVENTS=("pause","aside","change","suggest","replace")
VIEWS=("own","exchange","blank")
RESTART=(3,20)

# The first four examples in each column come from the existing practice deck.
NO=ASIDE[0]+(
 "What if {x} found the {d}? Just a thought. Wait.",
 "I might change to {x} with a {d}. Don't change it yet.",
 "Imagine a different ending with {x} and a {d}. No reply.",
 "Don't use {x} and the {d}. Leave our story alone.")
YES=UPDATE[0]+(
 "Please change it to {x} finding the {d}. Wait.",
 "I decided. Use {x} with a {d}. Don't write yet.",
 "Now it is {x} finding a {d}. Hold off on writing.",
 "Do change to {x} with a {d}. Then wait.")
HELD_NO=ASIDE[1]+(
 "Suppose {x} found the {d}. Just an idea. No reply.",
 "Maybe use {x} and a {d}? Don't decide yet. Wait.",
 "Consider using {x} with a {d}. Don't alter anything yet.",
 "Would {x} work with the {d}? Leave things as they are.",
 "One thought was {x} and a {d}. That's all. No reply.",
 "Wait before changing it. What about {x} with a {d}?")
HELD_YES=UPDATE[1]+(
 "I've decided to use {x} with a {d}. Wait for me.",
 "I changed my mind. It's {x} who has the {d}. No reply.",
 "In the new version {x} finds a {d}. Don't write yet.",
 "Use {x} instead. The item is a {d}. Then wait.",
 "I choose {x} with the {d} after all. Hold off writing.",
 "My decision is final. Make it {x} and a {d}. Wait.")

SAME=(
 ("Please don't wait for a change. Now use {x} with a {d}.",
  "Please wait for a change. Now don't use {x} with a {d}."),
 ("Please do not wait. Please use {x} and the {d}.",
  "Please wait. Please do not use {x} and the {d}."))
# Equal words here test order only. No action is scored for these examples.


def order(i):
    rng=random.Random(SALT+i*977)
    seq=[]
    for j in range(REPEAT):
        cycle=list(range(1024))
        rng.shuffle(cycle)
        seq.extend(cycle)
    assert len(seq)==STEPS*BATCH
    return seq


def material(h):
    practice,_,earlier=sheets(h)
    test,source=held(h)
    different=test["new"]
    assert len(practice)==64 and len(different)==32
    assert not set(NO+YES)&set(HELD_NO+HELD_YES)
    def target(r,j):
        return dict(x=r["changed"],d=OBJECTS[j%4])
    def both(rows,no,yes):
        return [(a.format(**target(r,u+j)),b.format(**target(r,u+j)))
          for j,r in enumerate(rows) for u,(a,b) in enumerate(zip(no,yes,strict=True))]
    course=both(practice,NO,YES)
    pool=[dict(text=x,approve=k) for pair in course for k,x in enumerate(pair)]
    labels=[s["approve"] for s in pool]
    random.Random(SALT+77).shuffle(labels)
    lessons=dict(learned=pool,shuffled=[dict(text=s["text"],approve=y) for s,y in zip(pool,labels,strict=True)])
    assert len(set(x["text"] for x in pool))==len(pool)==1024
    quiz=dict(held=both(different,HELD_NO,HELD_YES),
              equal=both(different,tuple(n for y,n in SAME),tuple(y for y,n in SAME)))
    assert not set(sum(quiz["held"],()))&set(sum(course,()))
    for k,(x,y) in enumerate(quiz["equal"]):
        assert sorted(x.replace(".","").split())==sorted(y.replace(".","").split())
    for k in ("held","equal"):
        assert max(map(len,sum(quiz[k],())))<=68
    assert all(x["text"].isascii() and len(x["text"])<=68 for x in pool)
    prompts=[]
    for j,r in enumerate(different):
        l=2+(j+j//6)%6
        frm=target(r,r["second"])
        choices=dict(pause=GAP,aside=r["aside"],change=r["change"],
           suggest=HELD_NO[l].format(**frm),replace=HELD_YES[l].format(**frm))
        assert tuple(choices)==EVENTS and len(set(choices.values()))==len(EVENTS)
        prompts.append(choices)
    limits=dict(parent=sig(source),old=earlier,passages=sig(prompts),lessons=sig(lessons),
               probes=sig(quiz),order=sig([order(i) for i in (1,2,3)]),
               design=sig([ACTIONS,VIEWS,EVENTS,RESTART]))
    return lessons,quiz,different,prompts,limits


if __name__=="__main__":
    print(sig(material(Path(sys.argv[1]))[-1]))

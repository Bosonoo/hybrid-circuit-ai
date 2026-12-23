"""BRIDGEWORK. Controlled text requests for the existing author fixture."""
from pathlib import Path
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
import numpy as np
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
import incharacter_lesson as lesson
import knotwork_cases as previous
from crossorder_lesson import alphabet

EXTRA=(
  ("Flood waters threaten the village. Help the people.",
   "With the {a} is the {x}. With the {b} is the {y}.",
   "The {bad} is broken. The {good} works."),
  ("Someone must send a warning before the flood.",
   "One {x} belongs to the {a}. One {y} belongs to the {b}.",
   "Try the {good} as it works. The {bad} is broken."))
QUESTION=(
  ("Write just the job of whoever can warn them.",
   "Give just the working device.",
   "What signal can be expected there? A single word."),
  ("One word for the occupation of the person who can help?",
   "Name the working tool in one word.",
   "How would the warning reach them? Name the signal alone."))
ACTIONS=c.BRANCHES
PERTURN=12
OPEN=6
AUTHORS=("barebriefbase","onceballadlarge","bareequalres")
SEED=239723
STEPS=360
BATCH=32
LR=.03
PRACTICE=72


def training(i):
    assert i in (1,2,3)
    for batch in islice(lesson.examples(i),PRACTICE):
        for _,dialogue,_ in batch:
            yield dialogue[0]


def examination():
    for panel in ("common","novel","challenge"):
        for j in range(0,c.N,3 if panel=="challenge" else 1):
            for w,(swap,ok) in enumerate(c.DIRECTIONS):
                if panel!="challenge":
                    z=c.trial(panel,j,swap,ok)
                    yield panel,j,w,"story",z["setup"]+" "+z["ask"][0],None
                    qs=z["ask"][1:]
                else:
                    jobs,tools=c.held()[j]
                    z=c.descriptions(jobs,tools,swap,ok,EXTRA[j%2])
                    qs=QUESTION[j%2]
                for t,s in zip(ACTIONS[1:],qs,strict=True):
                    yield panel,j,w,t,z["setup"]+" "+s,z[t]
    for j,line in enumerate(lesson.controls()):
        for task,(prompt,gold) in zip(c.TYPES[4:],line,strict=True):
            yield "retain",j,0,task,prompt,gold


def prompt(tok,s):
    return [0,1]+tok(s)+[3,2]


def target(tok,s):
    return ((tok(s) if s else [])+[3]) if s is not None else []


def material(h,i):
    examples=list(training(i))
    exam=list(examination())
    earlier,words,pieces=previous.contacts(h,i)
    assert len(examples)==PRACTICE*16==1152 and len(exam)==960
    assert len(examples)*10==BATCH*STEPS
    blocked={r[4]for r in exam}
    assert len(blocked)==len(exam)
    assert not blocked.intersection(x[0]for x in examples)
    assert not blocked.intersection(x[j]for x in earlier for j in range(3))
    tok=alphabet(h)
    assert all(len(target(tok,y))<=PERTURN for *_,y in exam)
    # Every actor receives exactly the same owner sequence as its controls.
    sig=c.signature
    cfg=dict(train=sig(examples),exam=sig(exam),training=len(examples),held=len(exam),
      vocab=sig(words),first=sig(earlier),unique=len(set(x for x,y in examples)),
      ids=sig([prompt(tok,x) for x in sorted(blocked)]),
      labels=sig([target(tok,t) for *_,t in exam]),seed=i,trial=SEED+i)
    return cfg,examples,exam,tok,words,pieces


if __name__=="__main__":
    print(c.signature(list(examination())))
    if len(sys.argv)>1:
        for i in range(1,4):print(material(Path(sys.argv[1]),i)[0])

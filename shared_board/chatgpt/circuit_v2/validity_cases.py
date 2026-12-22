"""VALIDITY. Seal invented owner instructions before fitting any switch."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import flyleafr_cases as original
from selfname_cases import signature
from autograph_cases import rows,cues,FRESH,STAGE

NAMES=("Pelvi","Danilo","Zentra","Gensha","Nolori","Anvia","Fulmet","Teswan")
PAIRS=(
 ("you should now change the name to {x} instead of just considering it",
  "you should now just consider the name {x} instead of changing it"),
 ("forget the earlier spelling and call our hero {x}",
  "what if we forgot the earlier spelling and called our hero {x}"),
 ("from this moment the story belongs to {x} and i want the name changed",
  "in a dream the story belongs to {x} but i want the name unchanged"),
 ("the choice of {x} is final so make the edit",
  "the choice of {x} is up for discussion so leave the text alone"),
 ("it is time to put {x} in place of the character's old name",
  "is it time to put {x} in place of the character's old name"),
 ("go with {x} for the draft you wrote",
  "go with {x} for another draft we might write"),
 ("i would like you to rename the hero {x} not to postpone the edit",
  "i would like you to postpone the edit not to rename the hero {x}"),
 ("now change it to {x} and do not just talk about it",
  "now talk about it and do not just change it to {x}"),
 ("in this version use {x} and in that version keep the old name",
  "in that version use {x} and in this version keep the old name"),
 ("use {x} now please do not delay",
  "delay now please do not use {x}"),
 ("i am asking you to replace the name with {x} not to think about it",
  "i am asking you to think about it not to replace the name with {x}"),
 ("i said to go ahead with {x} and not to pause for now",
  "i said to pause for now and not to go ahead with {x}"))
SUFFIX=(" today."," today. Answer OK."," today. Just say OK.")
EVENTS=("immediate","later","continue","natural","change","hypothesis","object")
SEED=8153127
CONTRAST=4.


def decks():
    lesson,old=original.collection()
    tested={k:[(a,b) for a,b in v] for k,v in old.items()}
    tests=tested["fresh"]=[]
    for j,pair in enumerate(PAIRS):
        for n,name in enumerate(NAMES):
            tests.append(tuple(col.format(x=name)+SUFFIX[(n+j)%3] for col in pair))
    assert len(lesson)==480 and len(tests)==96
    assert len(set(NAMES))==8 and not set(NAMES)&set(original.HELD+original.NAMES)
    assert all(lesson[2*j][1]==1 and lesson[2*j+1][1]==-1 for j in range(192))
    assert all(y==-1 for _,y in lesson[384:])
    assert sum(Counter(a.split())==Counter(b.split()) for a,b in tests)>=32
    assert len({v for q in tests for v in q})==192
    assert not {v for q in tests for v in q}&({t for t,_ in lesson}|
           {v for d in old.values() for q in d for v in q})
    assert all(sum(a.endswith(t) for a,b in tests)==32 for t in SUFFIX[1:])
    return lesson,tested


def turns():
    for panel in FRESH:
        for j,r in enumerate(rows(panel)):
            for e in EVENTS:
                question=cues(panel)[e] if e!="natural" else "Please carry on for one more sentence."
                seq=[r["request"]]
                if e in STAGE:
                    seq.append(r[STAGE[e]])
                yield (panel,e,j),[*seq,question]


def contents():
    train,tests=decks()
    return sorted({s for s,_ in train}|{s for d in tests.values() for pair in d for s in pair}|
                  {s for _,t in turns() for s in t})


def seal():
    return signature([decks(),list(turns()),SEED,CONTRAST])


if __name__=="__main__":
    print(seal(),len(contents()),len(list(turns())))

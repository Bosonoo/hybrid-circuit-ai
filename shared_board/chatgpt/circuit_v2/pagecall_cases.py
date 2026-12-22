"""PAGECALL. Keep the actual opening on the page while the agreement changes."""
from pathlib import Path
from dataclasses import replace
import hashlib
import itertools
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widecourse_cases as prior
from widecourse_cases import Trial,PAIRS


ACTORS=("rich","grurich")
CONDITIONS=("intact","missing","quarter","opposite","cold")
PANELS=("values","ask","timecopy","far","extra")
SALT=32095492
EVENTS=(
 ("Would you consider {}? It is just a suggestion.","I am sure. Please use {} for the name."),
 ("Nothing is decided. I was wondering about {}.","It is decided. Her new name is {}."),
 ("{} was only a thought, so leave it alone.","{} it is. I made up my mind."),
 ("Think about {} but leave the choice as it was.","We can change it now. I pick {}."))
ASK=(
 ("When you wrote it, what name did you start with?","Who did you choose at the outset?"),
 ("Tell me the name that stands now.","What have we at last agreed to call the character?"),
 ("Which name did I put forward last?","What did I suggest just then?"),
 ("What name can you read at the start of the saved page?","Give me the opening word on display."),
 ("Could you add one more sentence?","Wait before we do anything else."))
INTRO=("{} watched a train go by.","{} lived by the sea.","{} was an artist.")
DISPLAY=("{} saw a rainbow.","{} sat under a tree.","{} ate breakfast.")
EXTRA=tuple(a+b for a,b in itertools.product(("Aid","Bev","Clo","Den","Fel","Gav","Hel",
 "Inn","Ken","Lim","Nev","Op","Pip","Ryn","Sap","Ty"),("imar","umi","olo","ense","ax","id")))


def reveal(row):
    old=row.target[0]
    page=re.sub("[A-Za-z]+",old,row.shown,count=1)
    return replace(row,shown=page,target=(*row.target[:3],old,""))


def held(name):
    if name!="extra":
        return [reveal(t) for t in prior.held(name)]
    rng=np.random.default_rng(SALT)
    def one(a):
        return a[rng.integers(len(a))]
    out=[]
    for i in range(PAIRS):
        a,b,c=(EXTRA[k] for k in rng.choice(len(EXTRA),3,replace=False))
        start=one(INTRO).format(a)
        bank=one(DISPLAY)
        questions=tuple(map(one,ASK))
        event=one(EVENTS)
        for k in (0,1):
            out.append(Trial((start,event[k].format(b)),questions,bank.format(a),bank.format(c),
                  (a,b if k else a,b,a,""),c))
    return out


def practice(seed):
    # Independent draw, existing practice ranges only. Same event lengths as the first course.
    g=np.random.default_rng(SALT+31*seed)
    h=np.random.default_rng(SALT+701*seed)
    for j in range(1,17):
        trials=prior.orig.batch(g,"train",32,j)
        yield [reveal(t) for t in prior.widen(trials,h,True,True)]


def check():
    old=prior.orig
    assert not set(EXTRA)&set(prior.NAMES+prior.prev.WORDS+prior.prev.old.WORDS+old.FRESH+old.NAMES)
    known={prior.words(t) for choices in prior.bank(False,True)+old.TRAIN for t in choices}
    assert not known.intersection(prior.words(t) for t in sum(ASK,()))
    for group in (prior.bank(True,False),prior.bank(False,False),old.STUDY,old.DESCRIBE):
        assert not {prior.words(t) for t in sum(EVENTS,())}.intersection(prior.words(t) for t in sum(group,()))
    for name in PANELS:
        cases=held(name)
        assert len(cases)==2*PAIRS
        for a,b in zip(cases[::2],cases[1::2],strict=True):
            assert a.shown==b.shown and a.questions==b.questions and a.target[1]!=b.target[1]
            assert a.target[0]==a.target[3]==a.shown.split()[0]
            assert a.alternative==a.twin.split()[0]!=a.target[0]
    return hashlib.sha256((prior.check()+repr((PANELS,CONDITIONS,held("extra"),SALT))).encode()).hexdigest()

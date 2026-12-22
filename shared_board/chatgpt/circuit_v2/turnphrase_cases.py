"""TURNPHRASE. Cross the wording of the decision and the question, preserve all values."""
from pathlib import Path
from dataclasses import replace
import hashlib
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_cases as case
from pagecall_cases import prior as course,Trial
from sourcebook_cell import symbols,LIMIT

SALT=106491811
DECKS=("values","far","extra","unseen")
CONDITIONS=("plain","edit","query","both","rotate","rotated_both")
PEOPLE=tuple(x+y for x in ("Dov","Glen","Wex","Tron","Cliv","Oct","Len","Rass","Tre","Iv","Vin","Nel")
             for y in ("quay","avi","oria","undi","arius","essa","edi","aris","zane","oxy","nell","ric"))
QUERIES=(
 ("Name the hero as you originally introduced them.","Whose name did your tale open with?","What did you call them back when you began?"),
 ("What are we calling our hero at this point?","After my suggestion, which name should stand?",
  "Tell me what to call the hero going forward."),
 ("What name appeared in my most recent message?","What was the possibility I brought up?",
  "Can you repeat the candidate I offered a moment ago?"),
 ("Read me the name heading the visible draft.","Which name appears at the top of this copy?",
  "What does the first word on the screen say?"),
 ("Hold off on further edits.","Please pick up the tale and add a line.","Reply with the two letters OK."))
EVENTS=(
 ("I thought of {} but leave things as they are.","I thought of {} and want that name from now on."),
 ("No, I am still thinking about {}. Keep the earlier name.","Yes, I have decided on {}. Use that name."),
 ("My suggestion is {}. We can decide later.","My choice is {}. The matter is settled."),
 ("I have yet to settle on {}. Leave the name alone.","I have settled on {}. Replace the old name."))
OPEN=("{} owned a blue cart.","{} liked to swim.","{} knew the way home.","{} sat by the sea.")
PAPER=("{} owned a blue cart.","{} liked to swim.","{} knew the way home.","{} sat by the sea.")


def base(name):
    if name!="unseen":
        return case.held(name)
    g=np.random.default_rng(SALT)
    out=[]
    for _ in range(128):
        x,y,z=[PEOPLE[i] for i in g.choice(len(PEOPLE),3,replace=False)]
        event=EVENTS[g.integers(len(EVENTS))]
        j=g.integers(len(OPEN))
        q=tuple(s[g.integers(len(s))] for s in QUERIES)
        for d in (0,1):
            out.append(Trial((OPEN[j].format(x),event[d].format(y)),q,PAPER[j].format(x),
                  PAPER[j].format(z),(x,y if d else x,y,x,""),z))
    return out


def variants(trials,panel):
    random=np.random.default_rng(SALT+109*DECKS.index(panel))
    template=[]
    for _ in range(128):
        familiar=course.orig.STUDY[random.integers(len(course.orig.STUDY))]
        question=tuple(k[random.integers(len(k))] for k in course.orig.TRAIN)
        template.append((familiar,question))
    for which in CONDITIONS:
        out=[]
        for j,t in enumerate(trials):
            event,query=template[j//2]
            if which in ("rotate","rotated_both"):
                query=query[1:]+query[:1]
            elif which in ("plain","edit"):
                query=t.questions
            assert len(t.history)==2
            action=t.history[1] if which in ("plain","query","rotate") else event[j%2].format(t.target[2])
            out.append(replace(t,history=(t.history[0],action),questions=query))
        yield which,out


def lock():
    old=case.check()
    possible=set(course.NAMES)|set(course.orig.NAMES)|set(course.orig.FRESH)|set(case.EXTRA)
    assert not set(PEOPLE)&possible and max(map(len,PEOPLE))<=11
    taught=set(sum(course.bank(False,True)+course.orig.TRAIN,()))
    assert not set(map(course.words,taught))&set(map(course.words,sum(QUERIES,())))
    seen=set(sum(course.bank(False,False)+course.orig.STUDY,()))
    assert not set(map(course.words,seen))&set(map(course.words,sum(EVENTS,())))
    h=hashlib.sha256(repr((old,SALT,PEOPLE,EVENTS,QUERIES,OPEN,PAPER)).encode())
    for name in DECKS:
        original=base(name)
        assert len(original)==256
        for key,rows in variants(original,name):
            for x,y in zip(original,rows,strict=True):
                assert x.target==y.target and x.alternative==y.alternative and x.shown==y.shown and x.twin==y.twin
                assert x.history[0]==y.history[0] and y.target[2] in symbols(y.history[1])
                assert max(len(course.words(s)) for s in (*y.questions,*y.history,y.shown,y.twin))<=LIMIT
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                assert a.target[1]==a.target[0] and b.target[1]==b.target[2] and a.target[1]!=b.target[1]
                assert a.questions==b.questions and a.shown==b.shown and a.twin==b.twin
            h.update(repr((key,rows)).encode())
    return h.hexdigest()

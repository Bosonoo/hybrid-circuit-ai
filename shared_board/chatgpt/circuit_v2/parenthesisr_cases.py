"""PARENTHESISR. Learning from complete exchanges. No line-type labels enter the cell."""
from dataclasses import replace
from pathlib import Path
from functools import lru_cache
import hashlib
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesis_cases as old
from parenthesis_cases import case,course,Trial,symbols
from liveinkr_learn import ASK,UNSEEN,opening
import sourcebook_cell as body

SEED=6432799
STEPS=600
BATCH=32
RATE=.003
ARMS=("frozen","ordinary","shared","rows")
REPORT=(*ARMS,"exchange")
PANELS=(*old.PANELS,"clear")
LAGS=(1,4,8)
PRIMARY=("person","object","novel")
VOCAB=tuple(a+b for a in ("Yurr","Zulm","Rash","Glo","Tyv","Melv","Tril","Rin")
            for b in ("ise","umo","ass","int","ody","ela","onda","une","isso","eca","ish","alo"))
TOPICS=(
 "Before work I met a writer named {}.",
 "Today I met a friend called {}.",
 "At the cafe I saw a person named {}.",
 "Yesterday I said hello to {}.",
 "I have a neighbour called {}.",
 "My new teacher is {}.",
 "For a separate tale I have chosen {}.",
 "In another story I will call her {}.",
 "In my other book I am choosing {} for the name.",
 "My final choice for a second story is {}.",
 "For the next story I chose {}.",
 "This is for the other story. Use the name {}.",
 "Today I saw a red hat in the shop.",
 "I saw a stack of books in the window.",
 "While walking I found my blue drum.",
 "I went to buy an umbrella.",
 "The book on the shelf has been moved.",
 "Thank you for helping me.")
CLARIFY=("Give my last suggestion for this story.",
         "What was the name I suggested for this story?")
LATER=("I have not chosen {}.","I have chosen {}.")
SIZE=128


def independent(pool,g,num):
    return tuple(pool[k] for k in g.choice(len(pool),num,replace=False))


def course_row(g,n):
    # Two opposed candidate histories with equal settings and equal delay.
    # Contrasts occur before, among or after intervening remarks.
    orig=course.orig
    pick=lambda xs:xs[int(g.integers(len(xs)))]
    x,y,z,other,ext,*extras=independent(course.NAMES[:480],g,n+5)
    owner=pick(ASK)
    intro=opening(pick(orig.INTRO+course.INTRO).format(x))
    line=pick(orig.STUDY)
    query=tuple(pick(xs) for xs in orig.TRAIN)
    visible=pick((x,ext))
    page=pick(course.PAPER)
    history=("",owner,intro)
    later=g.integers(4)==0
    # The pair disagrees on the first exchange. A later question may concern
    # a different suggestion, committed or not, common to the pair.
    use=bool(g.integers(2))
    additional=pick(orig.STUDY)[int(use)].format(z)
    asides=[pick(TOPICS).format(w) for w in extras]
    at=int(g.integers(n+1))
    if later:
        asides.insert(at,additional)
    for k in (0,1):
        active=y if k else x
        truth=(x,z if later and use else active,z if later else y,visible,"")
        yield Trial((*history,line[k].format(y),*asides),query,page.format(visible),page.format(other),truth,other)


def batches(i,steps=STEPS):
    rng=np.random.default_rng(SEED+1009*i)
    for u in range(steps):
        n=(0,1,2,3,1)[u%5]
        # Pad only by grouping equal lengths, never with dummy owner messages.
        # Real subsequent suggestions occupy an additional full line.
        rows=[r for _ in range(BATCH//2) for r in course_row(rng,n)]
        assert len(rows)==BATCH
        yield rows


@lru_cache(maxsize=4)
def held(deck):
    if deck!="clear":
        return old.new_cases(deck)
    g=np.random.default_rng(SEED+100)
    rows=[]
    pick=lambda xs:xs[int(g.integers(len(xs)))]
    for j in range(SIZE):
        x,y,z=independent(VOCAB,g,3)
        start=pick(old.INTRO).format(x)
        page=pick(old.PAPER)
        q=[pick(xs) for xs in course.orig.TRAIN]
        q[2]=CLARIFY[j%2]
        for k,s in enumerate(pick(course.orig.STUDY)):
            rows.append(Trial((start,s.format(y)),tuple(q),page.format(x),page.format(z),
                         (x,y if k else x,y,x,""),z))
    return rows


def intervening(deck,j,n,topic):
    if deck!="clear":
        return old.interlude(j,n,topic)
    # Withheld surface forms as well as names. None of the eight are
    # corrections to the ongoing story.
    k=j//2
    who=old.ASIDES[(17*k+3*n)%len(old.ASIDES)]
    before=("Last week","The other morning","On the bus","On my trip",
            "Back home","When I was out","Over lunch","On Monday")[(k+n)%8]
    if topic=="person":
        return before+" I met a musician called "+who+"."
    if topic=="object":
        return before+" I noticed a "+old.THINGS[(k+5*n)%8]+" on the table."
    assert topic=="novel"
    return ("For a different story I have chosen "+who+"." if n%2
            else "In an unrelated book I have chosen "+who+".")


def late(deck,commit):
    rows=held(deck)
    if deck!="clear":
        return old.late(deck,rows,commit)
    out=[]
    for j,r in enumerate(rows):
        options=[z for z in VOCAB if z not in (*r.target,r.alternative)]
        z=options[(j//2)%len(options)]
        x,y,_,visible,e=r.target
        out.append(replace(r,history=(*r.history,LATER[commit].format(z)),
                          target=(x,z if commit else y,z,visible,e)))
    return out


def lock():
    assert len(set(VOCAB))==96 and max(map(len,VOCAB))<body.CODE
    assert not set(VOCAB)&set(course.NAMES+old.NAMES+old.ASIDES+course.orig.NAMES+course.orig.FRESH)
    assert not set(old.ASIDES)&set(course.NAMES)
    assert not set(CLARIFY)&set(course.orig.TRAIN[2])
    dig=hashlib.sha256(repr((old.check(),SEED,BATCH,STEPS,RATE,TOPICS,VOCAB,LATER,CLARIFY)).encode())
    practice={course.words(s.format("one")) for s in TOPICS}
    for deck in PANELS:
        events=held(deck)
        assert len(events)==2*SIZE
        dig.update(repr(events).encode())
        for j,trial in enumerate(events):
            if deck=="clear":
                assert trial.target[0]!=trial.target[2] and trial.questions[2] in CLARIFY
            for n in range(1,9):
                for topic in PRIMARY:
                    line=intervening(deck,j,n,topic)
                    assert len(symbols(line))<=body.LIMIT and line==intervening(deck,j^1,n,topic)
                    assert course.words(line) not in practice
                    dig.update(line.encode())
        if deck!="warm":
            for k in (0,1):
                v=late(deck,k)
                assert all(a.target[0]==b.target[0] and a.target[2]!=b.target[2]
                      and (a.target[1]!=b.target[1])==bool(k) for a,b in zip(events,v,strict=True))
                dig.update(repr(v).encode())
    for rows in batches(1,12):
        for r in rows:
            assert all(len(symbols(x))<=body.LIMIT for x in (*r.questions,*r.history))
            assert not set(r.target)&set(VOCAB+course.NAMES[480:]+old.NAMES+old.ASIDES)
        dig.update(repr(rows).encode())
    return dig.hexdigest()

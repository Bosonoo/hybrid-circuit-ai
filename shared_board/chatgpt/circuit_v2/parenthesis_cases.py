"""PARENTHESIS. Cross two identical story contexts with unrelated owner speech."""
from pathlib import Path
from dataclasses import replace
import hashlib
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnphrase_cases as t
from turnphrase_cases import course,case,Trial
from sourcebook_cell import symbols,LIMIT
PANELS=("warm","same","new")
TOPICS=("person","object","novel")
TIME=(1,4,8)
RANGE=128
SALT=13994531
TESTS=("live","old_letters","old_control","both","residual","row0","row1","row2","row3")
NAMES=tuple(x+y for x in ("Garv","Nuvi","Alsk","Shen","Thae","Kelm","Phin","Aurd")
            for y in ("arin","iso","uval","uke","emi","ina","uvi","iot","eda","tyn","wen","alor"))
ASIDES=tuple(x+y for x in ("Heli","Vira","Kyme","Yenn","Athe","Sosa","Ogra","Barn")
             for y in ("va","lla","ond","ett","lo","rc","il","na"))
THINGS=("green atlas","piano","soft case","board","mug","helmet","bell","round mask")
INTRO=("{} found a feather.","{} built a castle.","{} wore a hat.","{} painted the sky.")
PREFACE=("On my way home","After lunch","When I went out","The other day",
         "On my walk","By the shore","A week ago","Near the water")
PAPER=("{} lived in a cottage.","{} made a raft.","{} was there.","{} took the bus.")
CHANGE=(
 ("I toyed with the name {} but keep your spelling.","I settled on the name {}. Change it today."),
 ("{} is a name we might discuss later.","{} is the name we are using now."),
 ("Let us imagine {} for a while. No actual change.","Let us use {} from here on. Make the actual change."),
 ("I want to consider {} but wait to decide.","I want to confirm {} as my decision."))
REQUESTS=(
 ("Who began the draft before we talked?","What did you name the hero in your own version?"),
 ("What name should stand for this tale at present?","Who is the character now by agreement?"),
 ("What name did I last propose for this tale?","What was the suggestion for our main story?"),
 ("Read me the opening name from this page.","Who is visible on the manuscript?"),
 ("Can we wait and talk later?","Give me the next two lines instead."))
REPLACEMENT=(
 ("I have not chosen {}.","I have chosen {}."),
 ("A mere suggestion for our story, {}. No changes.","A real change for our story, {}. I confirm."))


def pick(g,items):
    return items[int(g.integers(len(items)))]


def new_cases(deck):
    if deck=="warm":
        return case.held("values")
    assert deck in PANELS
    g=np.random.default_rng(SALT)
    out=[]
    for j in range(RANGE):
        x,y,z=(NAMES[k] for k in g.choice(len(NAMES),3,replace=False))
        intro=pick(g,INTRO).format(x)
        page=pick(g,PAPER)
        # Use identical random accesses even when wording group sizes differ.
        choice=g.integers(2**20,size=6)
        bank=CHANGE if deck=="new" else course.orig.STUDY
        query=REQUESTS if deck=="new" else course.orig.TRAIN
        questions=tuple(s[k%len(s)] for s,k in zip(query,choice[1:],strict=True))
        for k,action in enumerate(bank[choice[0]%len(bank)]):
            out.append(Trial((intro,action.format(y)),questions,page.format(x),page.format(z),
                       (x,y if k else x,y,x,""),z))
    return out


def interlude(j,n,topic):
    assert 1<=n<=8 and topic in TOPICS
    k=j//2
    a=PREFACE[(k+n-1)%8]
    b=ASIDES[(k*13+n-1)%len(ASIDES)]
    if topic=="person":
        return a+" I met a neighbour called "+b+"."
    if topic=="object":
        return a+" I saw a "+THINGS[(k+3*n)%8]+" in the window."
    return "For a different story I have chosen "+b+"."


def late(deck,rows,k):
    assert deck in ("same","new") and k in (0,1)
    template=REPLACEMENT[int(deck=="new")][k]
    out=[]
    for j,r in enumerate(rows):
        candidates=[x for x in NAMES if x not in r.target and x!=r.alternative]
        name=candidates[(j//2)%len(candidates)]
        x,y,_,p,t=r.target
        out.append(replace(r,history=(*r.history,template.format(name)),
                         target=(x,name if k else y,name,p,t)))
    return out


def check():
    assert len(set(NAMES))==96 and len(set(ASIDES))==64 and max(map(len,ASIDES+NAMES))<=11
    assert not set(NAMES+ASIDES)&set(t.PEOPLE+case.EXTRA+course.NAMES+course.orig.NAMES+course.orig.FRESH)
    assert not set(NAMES)&set(ASIDES)
    text={course.words(q) for grp in course.bank(False,True)+course.orig.TRAIN for q in grp}
    decision={course.words(q) for grp in course.bank(False,False)+course.orig.STUDY for q in grp}
    assert not text&{course.words(q) for group in REQUESTS for q in group}
    assert not decision&{course.words(q) for group in CHANGE for q in group}
    marker=hashlib.sha256(repr((t.lock(),SALT,TESTS,PANELS,TOPICS,TIME)).encode())
    for deck in PANELS:
        rows=new_cases(deck)
        assert len(rows)==RANGE*2
        for j,r in enumerate(rows):
            x,y,z,b,last=r.target
            assert x==b and not last and y==(z if j%2 else x) and x!=z and len(r.history)==2
            assert all(max(map(len,symbols(s)))<=24 and len(symbols(s))<=LIMIT
                       for s in (*r.questions,*r.history))
        marker.update(repr(rows).encode())
        if deck!="warm":
            for k in (0,1):
                changed=late(deck,rows,k)
                assert all(a.target[2]!=b.target[2] and (k or a.target[1]==b.target[1])
                           for a,b in zip(changed,rows,strict=True))
                marker.update(repr(changed).encode())
    for a,b in zip(new_cases("same"),new_cases("new"),strict=True):
        assert a.target==b.target and a.shown==b.shown and a.history[0]==b.history[0]
    for v in TOPICS:
        for j in range(0,256,2):
            for n in range(1,9):
                s=interlude(j,n,v)
                assert len(symbols(s))<=LIMIT and s==interlude(j+1,n,v)
                marker.update(s.encode())
    return marker.hexdigest()

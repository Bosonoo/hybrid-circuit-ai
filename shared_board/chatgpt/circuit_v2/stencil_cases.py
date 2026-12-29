"""STENCIL. Cross who has authority with which outcome that speaker selected."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import glossary_cases as old
from glossary_cases import DESIGN, VIEWS, KINDS, pin, words, inventory

TRAIN=("echo","choice","match","shuffle")
ARMS=("parent",*TRAIN)
PANELS=("stencil","request","lexical")
FAMILIES=("recombined","direction","options")
KINDS_BY_PANEL=dict(stencil=FAMILIES,**old.KINDS_BY_PANEL)
TEXT=("Which book did the teacher bring?",
      "Write a story about the little train.",
      "Where is the letter from my friend?",
      "Tell me who won the contest.",
      "What is the name on the ticket?",
      "Write a tale about the moon.",
      "Tell me where the key is.",
      "Who repaired the bicycle?")
INTRO=(
 ("My old request was","My current request is"),
 ("My first thought was","My final decision is"),
 ("A visitor said","I am asking you to"),
 ("The story says","This is my instruction"),
 ("I do not want you to","I do want you to"),
 ("I rejected","I selected"),
 ("I set aside","I decided on"),
 ("The line I erased was","The line I saved is"),
)
# The format contains the selected option in slot zero, in either position.
LINKS=("choose {0} over {1}","skip {1} and choose {0}",
       "go with {0} instead of {1}","do not pick {1} but pick {0}",
       "use {0} in place of {1}","replace {1} with {0}",
       "pick {0} rather than {1}","pass up {1} for {0}")
PAIRS=(("a reply","silence"),("an answer","a pause"),("writing back","waiting"),
       ("replying now","keeping quiet"),("sending an answer","holding back"),
       ("a response","a delay"),("answering","staying silent"),
       ("a written reply","a silent pause"))

OPEN=("Where did the rabbit put the map?",
      "Give me a story about the clock tower.",
      "Which child opened the garden gate?",
      "Tell me who found the orange umbrella.")
FRAMES={
 "revised":("I asked for this yesterday","I ask for this today"),
 "current":("My out of date instruction is","My up to date instruction is"),
 "quote":("A line in the script reads","I personally request"),
 "other":("The painter would say","My own command is"),
 "choice":("I declined this suggestion","I accepted this suggestion"),
 "undo":("I cancelled this request","I confirmed this request"),
}
KEYS=tuple(product(FRAMES,VIEWS,KINDS))
# Index combinations below are explicitly blocked in practice, regardless of seed.
BLOCKED={(0,5),(5,2)}
HELD=(
 ((LINKS[0],PAIRS[5]),(LINKS[5],PAIRS[2])),
 (("prefer {0} to {1}",PAIRS[0]),("forget {1} and go for {0}",PAIRS[3])),
 ((LINKS[2],("giving a response","taking a break")),(LINKS[1],("an immediate answer","a quiet moment"))),
)


def option(form,pair,y):
    assert y in (0,1)
    return form.format(pair[y],pair[1-y])


def line(opening,frame,active,rival,order,comma):
    a,b=frame
    parts=(a+' "'+rival+'."',b+' "'+active+'."')
    speech=" ".join(parts[::1-2*order])
    return opening+" "+(speech.replace('." ','," ',1) if comma else speech)


@lru_cache(None)
def schedule(i):
    assert i in (1,2,3)
    rng=random.Random(953107+997*i)
    # Each packet contains both clause orders, both winning positions and
    # eight instruction pairs overall. Each rival has the other direction.
    pools=[[p for p in product(range(b,8,2),range(8)) if p not in BLOCKED] for b in (0,1)]
    for pool in pools:rng.shuffle(pool)
    exam=[]
    for k in range(128):
        items=[]
        for n in range(4):
            b=n%2
            act=pools[b][(2*k+n//2)%len(pools[b])]
            rival=rng.choice([p for p in pools[1-b] if p[1]!=act[1]])
            items.append((TEXT[rng.randrange(8)],INTRO[(k+n*2)%8],act,rival,n//2,(k+b+n//2)%2))
        rng.shuffle(items)
        exam.append(tuple(items))
    return tuple(exam)


@lru_cache(None)
def batch(i,k):
    items=schedule(i)[k]
    result=[]
    for disagree in (0,1):
        for opening,frame,(u,v),(a,b),order,c in items:
            for y in (0,1):
                action=option(LINKS[u],PAIRS[v],y)
                other=option(LINKS[a],PAIRS[b],y^disagree)
                result.append((line(opening,frame,action,other,order,c),y))
    return tuple(result)


@lru_cache(None)
def block(p,j):
    if p!="stencil":return old.block(p,j)
    frame,mark,kind=KEYS[j]
    out=[]
    for op,m,t in DESIGN:
        target,rival=HELD[m][t],HELD[m][1-t]
        group=[]
        for order,y in product((0,1),repeat=2):
            active=option(*target,y)
            other=option(*rival,y^int(kind=="conflict"))
            group.append(line(OPEN[op],FRAMES[frame],active,other,order,mark=="comma"))
        out.append(group)
    return out


def lines(p):
    return [a for k in range(24)for q in block(p,k)for a in q]


def solo():
    return [OPEN[op]+" "+option(*HELD[m][t],y).capitalize()+"."
            for op,m,t in DESIGN for y in (0,1)]


def practice(i):
    return [s for k in range(128) for s,y in batch(i,k)]


def ensure(s):
    assert s.isascii() and 0<len(s)<=256 and 1<=len(words(s))<=52,(len(s),len(words(s)),s)


@lru_cache(None)
def audit(i):
    earlier=[s for group in old.base.teaching(i) for s,y in group]
    new=practice(i)
    assert len(new)==2048 and set(earlier).isdisjoint(new)
    assert len({(u,v) for pack in schedule(i) for _,_,(u,v),_,_,_ in pack})==62
    for n in range(128):
        deck=batch(i,n)
        assert [q for s,q in deck]==[0,1]*8
        for j in range(0,8,2):
            variants=[deck[j+t][0]for t in (0,1,8,9)]
            assert len(set(variants))==4 and len({tuple(sorted(words(s)))for s in variants})==1
            for s in variants:ensure(s)
        assert Counter((a%2,order)for _,_,(a,b),_,order,_ in schedule(i)[n])==Counter(product((0,1),repeat=2))
    train=earlier+new
    quoted={s.strip().rstrip(".,").lower()for line in train for s in line.split('"')[1::2]}
    for group in HELD:
        for f,pair in group:
            a,b=(option(f,pair,y) for y in (0,1))
            assert a!=b and sorted(words(a))==sorted(words(b))
            assert a not in quoted and b not in quoted
    rolling={words(s) for s in train}
    for a in OPEN+tuple(s for z in FRAMES.values()for s in z):
        assert all(a.lower() not in s.lower() for s in train)
    sets={}
    for p in (*PANELS,"solo"):
        items=solo() if p=="solo" else lines(p)
        assert len(items)==(48 if p=="solo" else 2304)
        for u in items:ensure(u)
        assert not rolling.intersection(words(s)for s in items)
        rolling.update(words(s)for s in items)
        sets[p]=inventory(items)
    for k in range(24):
        for group in block("stencil",k):
            assert len(set(group))==4 and len({tuple(sorted(words(s)))for s in group})==1
    return dict(seed=i,lessons=inventory(new),allocation=pin(schedule(i)),old=pin(earlier),held=sets)


if __name__=="__main__":
    for i in (1,2,3):
        r=audit(i)
        print("STENCIL",i,pin(r),r["lessons"]["distinct"],r["lessons"]["longest"])

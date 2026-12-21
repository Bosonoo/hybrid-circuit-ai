"""TRESTLE. Pair an identical history with opposite reference questions."""
from pathlib import Path
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portage_cases as previous
from portage_cases import (exam,signature,STEPS,ROWS,PARENTS,answer,request,tell,bits)

SEED=9360481
COURSES=("addition","product")
WIDTH=128
EVALUATION=(
    ("familiar",("red","blue"),("bakery","hall"),(0,1,2)),
    ("recombined",("white","green"),("farm","shop"),(0,1,2)),
    ("outside",("purple","orange"),("market","castle"),(0,1,2)))
THIRD="Where was the {c} case sent? Please give one word."
TASKS=(4,5,7,0,1,2,3,4)


def situation(rng):
    while True:
        s=previous.situation(rng)
        if all(set(s[4:6])!=set(c) and set(s[6:8])!=set(p) for _,c,p,_ in EVALUATION):
            return s


def reverse(scene):
    a,s,x,home,u,v,b,c=scene
    return a,s,x,home,v,u,b,c


def stream(seed,step,k):
    """Four groups of two. Groups 0 and 1 use the same scene with reversed routes."""
    assert 0<=step<STEPS and 0<=k<4
    direct=k<2 or step%2==0
    z=k//2 if direct else k
    r=random.Random(SEED+seed*970013+step*151+z)
    scene=situation(r)
    ver=r.randrange(3)
    wording=r.randrange(3)
    decoy=r.random()<.3
    j=r.randrange(64)
    if direct:
        j^=(k%2)*4
        text=tell(j,scene,ver,decoy)
        query=[request(6,s,wording) for s in (scene,reverse(scene))]
        cols=scene[4:6]
        rooms=scene[6:8]
        assert query[0]!=query[1] and all(c in q for c,q in zip(cols,query,strict=True))
        order=[0,1]
        r.shuffle(order)
        pair=[(text+" "+query[b],rooms[b^bits(j)[2]]) for b in order]
        assert pair[order.index(0)][1]==answer(j,scene,6)
        return 6,[j]*2,scene,query,pair
    q=TASKS[((step//2)*2+k-2)%len(TASKS)]
    def want(t):
        return answer(t,scene,q)
    changes=[b for b in range(6) if want(j)!=want(j^(1<<b))]
    order=[j,j^(1<<r.choice(changes))]
    r.shuffle(order)
    query=request(q,scene,wording)
    pair=[(tell(x,scene,ver,decoy)+" "+query,want(x)) for x in order]
    return q,order,scene,[query]*2,pair


def expected(edition,j,target):
    assert not bits(j)[4]
    return EVALUATION[edition][2][target^bits(j)[2]]


def account(edition,j,version):
    _,cols,places,_=EVALUATION[edition]
    table=dict(zip((*exam.COLOURS,*exam.ROUTES),(*cols,*places),strict=True))
    return re.sub(r"\b(red|blue|bakery|hall)\b",lambda m:table[m[0]],exam.tell(j,version))


def challenge(edition,w,target):
    c=EVALUATION[edition][1][target]
    if w==2:
        return THIRD.format(c=c)
    return re.sub(r"\bred\b",c,exam.ask(w,6))


def lock():
    strings=[account(i,j,f) for i in range(3) for j in range(64) for f in exam.TELLINGS]
    asks=[challenge(i,w,b) for i in range(3) for w in (0,1,2) for b in (0,1)]
    return signature([previous.lock(),SEED,STEPS,COURSES,WIDTH,ROWS,TASKS,EVALUATION,strings,asks])

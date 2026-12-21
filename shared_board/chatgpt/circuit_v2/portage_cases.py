"""PORTAGE. Matched transfers. Labels and the changed factor stay in the teacher."""
from pathlib import Path
import random
from itertools import combinations
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import violin_cases as exam
from violin_cases import bits,signature

SEED=8237103
STEPS=1024
COURSES=("ordinary","paired")
PARENTS=("onceballadlarge","barebriefbase","bareequalres")
COLOURS=("red","blue","white","green","black","yellow")
ROOMS=("hall","bakery","school","mill","tower","farm","library","shop")
HOME=("studio","cottage","house","station")
NAMES=("Alice","Bob","Ella","George","Molly","Tom","Ada","Finn","Anna","Bill")
THINGS=("ball","letter","book","crown","watch","stone","scarf","flute","shell","note")
ROWS=(0,1,2,5,8,10,11,12)
FIRST=("In the {home}, {a} had one {x}. {a} put the {x} into the {m} case {rel} putting it into the {b} case.",
       "{a} had a single {x} at the {home}. {a} packed the {x} in the {m} case {rel} packing it in the {b} case.",
       "At the {home}, {a} put the only {x} in the {m} case {rel} placing it in the {b} case.")
CHANGE=(("The {x} stayed in the second case.","The {x} came out and stayed at the {home}."),
        ("{a} left the {x} inside the last case.","{a} removed the {x} and kept it at the {home}."),
        ("{a} kept the {x} inside the second case.","{a} took the {x} out at the {home} and left it there."))
AWARE=(("{s} missed this next part and got no news.","{s} saw the next part too."),
       ("{s} was away for the following step. Nobody told {s}.","{s} was present for the following step."),
       ("{s} left and missed what happened next.","{s} stayed to watch the next step."))
BEFORE=("{s} saw the transfer and knew both routes. {s} expected no further changes.",
        "{s} saw the {x} change cases. {s} knew the destinations and assumed it would stay in its last case.",
        "{s} saw both moves and knew the routes. {s} expected the {x} to stay put.")
MOTION=("The {c} case went to the {p}.","The {c} case travelled to the {p}.","Someone took the {c} case to the {p}.")
ASIDE=(" A toy went to the bridge. Nobody sent the {x} there.",
       " {a} thought about the river. The {x} never went there.",
       " A rumour that the {x} went to the bridge was false.")
REQUEST=(
 ("Which colour did I mention first?","What was the first colour named?","Which case colour came first in my words?"),
 ("Which colour case held the {x} first?","What colour case was it put in first?","Which was its first case in time?"),
 ("Which was the second case in time?","What colour case did the {x} enter last?","What was the last colour case it went inside?"),
 ("What colour case contains it now? Say none if neither.","Which case is the {x} in now, or none?","Give the present case colour or none."),
 ("At the end, where is the {x}?","Where can {a} find the {x} now?","Give its actual location now."),
 ("Where does {s} think the {x} ended up?","Where would {s} look for it?","What location does {s} expect?"),
 ("Where did the {c0} case end up?","Give the destination of the {c0} case.","To what place did the {c0} case travel?"),
 ("Where would it be if it stayed in the first case throughout?","If the {x} never left its first case where would it be?",
  "Where would it have gone if it had remained in the original case?"))
FORMAT=(" Just one word."," Give one word."," One word please.")


def choices(pool):
    return [pair for pair in combinations(pool,2) if pair!=pool[:2]]


def situation(rng):
    a,s=rng.sample(NAMES,2)
    pick=rng.choice
    colours=rng.sample(pick(choices(COLOURS)),2)
    places=rng.sample(pick(choices(ROOMS)),2)
    return (a,s,pick(THINGS),pick(HOME),*colours,*places)


def tell(j,scene,form,noise=False):
    m,f,d,o,r,w=bits(j)
    a,s,x,home,*where=scene
    cols,rooms=where[:2],where[2:]
    rel="before" if m==f else "after"
    fill=dict(a=a,s=s,x=x,m=cols[m],b=cols[1-m],home=home,rel=rel)
    seq=[FIRST[form],BEFORE[form],AWARE[form][w],CHANGE[form][r]]
    seq.extend(MOTION[form].format(c=cols[k],p=rooms[d^k]) for k in (o,1-o))
    return (" ".join(seq)+(ASIDE[form] if noise else "")).format(**fill)


def answer(j,scene,q):
    # Independent chronological simulation for the teacher.
    m,f,d,o,r,w=bits(j)
    _,_,_,home,c0,c1,p0,p1=scene
    cols=[c0,c1]
    route=dict(zip(cols,([p1,p0] if d else [p0,p1]),strict=True))
    first=cols[f]
    second=cols[1-f]
    carried="none" if r else second
    observer=carried if w else second
    route["none"]=home
    return (cols[m],first,second,carried,route[carried],route[observer],route[c0],route[first])[q]


def request(q,scene,wording):
    a,s,x,_,c0,_,_,_=scene
    return REQUEST[q][wording].format(a=a,s=s,x=x,c0=c0)+FORMAT[wording]


def examples(seed,step,k):
    assert 0<=step<STEPS and 0<=k<4
    r=random.Random(SEED+seed*970013+step*151+k)
    scene=situation(r)
    ver=r.randrange(3)
    wording=r.randrange(3)
    decoy=r.random()<.3
    q=(step*4+k)%8
    j=r.randrange(64)
    def want(i):
        return answer(i,scene,q)
    different=[n for n in range(6) if want(j)!=want(j^(1<<n))]
    assert different
    other=j^(1<<r.choice(different))
    order=[j,other]
    r.shuffle(order)
    query=request(q,scene,wording)
    group=[(tell(x,scene,ver,decoy)+" "+query,want(x)) for x in order]
    return q,order,scene,query,group


def control(j):
    """Practice syntax, same held item and impossible-in-practice colour and place pairs."""
    scene=("Olera","Sam","violin","studio","red","blue","bakery","hall")
    assert tuple(answer(j,scene,q) for q in range(8))==exam.gold(j)
    return tell(j,scene,0),[request(q,scene,0) for q in range(8)]


def lock():
    return signature([exam.lock(),SEED,STEPS,COURSES,PARENTS,COLOURS,ROOMS,HOME,NAMES,THINGS,ROWS,
            FIRST,CHANGE,AWARE,BEFORE,MOTION,ASIDE,REQUEST,FORMAT,[control(j) for j in range(64)]])

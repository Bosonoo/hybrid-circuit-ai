"""Unlabelled event stream for testing learning of two-place relations.

Reference generation and scoring live here. Only lower-case character currents
reach the model. Names, role order and question number never enter separately.
"""
import argparse
import itertools
import json
import random
import re
import string
from functools import lru_cache
from pathlib import Path
from hashlib import sha256

import numpy as np

OBJECTS=("star","kite","ball","drum","lamp","flag","moon","boat")
TRANSFER=("{a} gave the {o} to {b}.","{b} received the {o} from {a}.",
          "{a} gives the {o} to {b}.","{b} receives the {o} from {a}.",
          "{a} passed the {o} to {b}.","{b} got the {o} from {a}.")
KEPT=("{c} keeps the {p}.","{c} kept the {p}.","{c} looks after the {p}.")
OTHER=("The {o} was passed by {a} to {b}.","The {o} went to {b}, a gift from {a}.")
Q=(("Who gave the {o} away?","Who passed the {o}?"),
   ("Who has the {o} now?","Who received the {o}?"),
   ("Who kept the {p}?","Who looks after the {p}?"))
WAIT=("Imagine that ","Suppose ","Just pretend ")
DENY=("Ignore this, ","It is false that ","Do not believe this, ")
REAL=("Correction, ","Actually, ","The new report is that ")
SETS=("ordinary","correction","hypothetical","denial","combination","long","phrasing","same")
TRAIN=("ordinary","correction","hypothetical","denial")
PAIR_N=128
SLOTS=14
WORD=10
CHARS=string.ascii_lowercase+".?,"
FIXED=("nia","sam","eli","tom","joy","may","kit","max")
V=set(re.findall("[a-z]+",str([TRANSFER,KEPT,OTHER,Q,WAIT,DENY,REAL,OBJECTS]).lower()+" repeat remember whom please should"))
pool=["".join(w) for w in itertools.product(string.ascii_lowercase,repeat=3)
      if "".join(w) not in V and "".join(w) not in FIXED]
rng=random.Random(465018)
rng.shuffle(pool)
PRACTICE=tuple(pool[:4096])
HELD=tuple(pool[4096:5120])
del pool,rng


@lru_cache(None)
def letter_codes(w):
    assert len(w)<=WORD
    return tuple(CHARS.index(c)+1 for c in w)+(0,)*(WORD-len(w))


def optical(sentence):
    s=sentence.lower()
    assert all(c in CHARS+" " for c in s)
    words=re.findall(r"[a-z]+|[.,?]",s)
    assert len(words)<=SLOTS and words[-1] in ".?",sentence
    x=np.zeros((SLOTS,WORD),np.uint8)
    x[:len(words)]=[letter_codes(w) for w in words]
    return x


def answers(names):
    return np.array([letter_codes(w)[:3] for w in names],np.uint8)-1


def paint(text,a,b,c,o,p):
    return text.format(a=a,b=b,c=c,o=o,p=p)


def story(r,kind,count,roster,paired):
    x,y,c,old1,old2=r.sample(roster,5)
    o=r.choice(OBJECTS[:6])
    p=r.choice(OBJECTS[2:])
    if kind=="combination":
        o,p=r.choice(OBJECTS[6:]),r.choice(OBJECTS[:2])
    if kind=="same":
        o=p=r.choice(OBJECTS[2:6])
    event=r.choice(TRANSFER if kind!="phrasing" else OTHER)
    keep=r.choice(KEPT)
    others=[k for k in OBJECTS[2:6] if k not in (o,p)]
    ask=[paint(r.choice(forms),x,y,c,o,p) for forms in Q]
    earlier=paint(r.choice(TRANSFER),old1,old2,c,o,p)
    # The same distractors, styles and questions on opposite histories.
    if kind=="correction":
        assertions=[earlier,r.choice(REAL)+event]
    elif kind in ("hypothetical","denial"):
        prefix=r.choice(WAIT if kind=="hypothetical" else DENY)
        assertions=[event,prefix+earlier]
    else:
        assertions=[event]
    assertions.insert(r.randrange(len(assertions)+1),keep)
    assert len(assertions)<=count
    while len(assertions)<count:
        m,n,h=r.sample(roster,3)
        u,t=r.choice(others),r.choice(others)
        sentence=paint(r.choice(TRANSFER+KEPT),m,n,h,u,t)
        # Slot before first or after last is as likely as one in between.
        assertions.insert(r.randrange(len(assertions)+1),sentence)
    rows=[]
    for a,b in ([(x,y),(y,x)] if paired else [(x,y)]):
        lines=[paint(line,a,b,c,o,p) for line in assertions]
        rows.append((lines,tuple(ask),(a,b,c)))
    return rows


def practice(r,step):
    if step<=500:
        a,b,c=r.sample(PRACTICE,3)
        o,p=r.choice(OBJECTS[:6]),r.choice(OBJECTS[2:])
        slot=r.randrange(3)
        lesson=r.choice(TRANSFER if slot<2 else KEPT)
        lines=[paint(lesson,a,b,c,o,p)]
        question=paint(r.choice(Q[slot]),a,b,c,o,p)
        value=(a,b,c)[slot]
    else:
        kind=r.choice(TRAIN)
        lines,q,truth=story(r,kind,3 if step<=1200 else 6,PRACTICE,False)[0]
        slot=r.randrange(3)
        question=q[slot]
        value=truth[slot]
    if r.random()<.06:
        value=r.choice(PRACTICE)
        lines[r.randrange(len(lines))]="Please remember "+value+"."
        question="Whom should i repeat?"
    return lines+[question],value


def deck(kind):
    r=random.Random(831099+3083*SETS.index(kind))
    count=12 if kind=="long" else 4
    return [story(r,kind,count,HELD,True) for _ in range(PAIR_N)]


def fixture():
    r=random.Random(731665)
    rows=[]
    for _ in range(PAIR_N):
        a,b,c=r.sample(FIXED,3)
        s=r.randrange(2)
        lines=[TRANSFER[2+s],KEPT[0]]
        if r.random()<.5:
            lines.reverse()
        questions=tuple(paint(z[0],a,b,c,"star","moon") for z in Q)
        rows.append([([paint(line,x,y,c,"star","moon") for line in lines],questions,(x,y,c))
                     for x,y in ((a,b),(b,a))])
    return rows


def token_deck(data):
    trials=[]
    gold=[]
    for pair in data:
        for lines,ask,names in pair:
            trials.append(np.stack([optical(line) for line in lines+list(ask)]))
            gold.append(answers(names))
    return np.stack(trials),np.stack(gold)


def mark(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def lessons(folder,seed):
    d=folder/("v2parcelschool"+str(seed))
    d.mkdir(exist_ok=False)
    r=random.Random(173471+seed)
    stages=[]
    for start,end,n in ((1,500,2),(501,1200,4),(1201,2400,7)):
        x=np.zeros((end-start+1,64,n,SLOTS,WORD),np.uint8)
        y=np.zeros((len(x),64,3),np.uint8)
        for t in range(len(x)):
            for j in range(64):
                lines,value=practice(r,t+start)
                x[t,j]=np.stack([optical(z) for z in lines])
                y[t,j]=answers([value])[0]
        with (d/("stage"+str(n)+".npz")).open("xb") as out:
            np.savez(out,x=x,y=y)
        stages.append(dict(start=start,end=end,n=n,x=mark(x),y=mark(y)))
        print(seed,end,n,mark(x)[:12],mark(y)[:12],flush=True)
    path=d/"cases.json"
    with path.open("x",encoding="ascii") as f:
        json.dump(dict(seed=seed,stages=stages,code=sha256(Path(__file__).read_bytes()).hexdigest()),f)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("root",type=Path)
    a=q.parse_args()
    for k in (1,2,3):
        lessons(a.root,k)

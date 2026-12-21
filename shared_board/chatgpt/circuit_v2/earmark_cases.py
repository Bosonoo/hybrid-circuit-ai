"""EARMARK. Same opening prompt with four admissible histories, matched lessons each update."""
from hashlib import sha256
from pathlib import Path
from random import Random
import re

import numpy as np
from tokenizers import Tokenizer
from notepad_cases import sig,fresh,turn
from coda_cases import OBJECTS,ENDS,NEXT,CHAT,ASIDE,UPDATE,STOP,ALPHABET
from surpriser_cases import TEACH
from surprise_cases import FORMS

SEED=41832771
N=128
GROUP=8
BATCH=6*GROUP
UPDATES=1024
TRIALS=16
ARMS=("linked","prior")
VARIANTS=("parent","linked","prior","cut")
NEW=("Begin a story where {n} finds {s}.",
     "Write how {n} came upon {s}. One line.",
     "Start a story. Let {n} discover {s}.",
     "Tell me how {n} found {s}. Start the story.")


def order(i):
    rng=np.random.default_rng(SEED+i)
    passes=UPDATES*GROUP//N
    looks=np.array([[rng.permutation(N) for _ in range(passes)] for b in range(3)])
    sets=looks.reshape(3,UPDATES,GROUP).transpose(1,0,2)
    full=(sets[:,0,:,None]*4+np.arange(4)).reshape(UPDATES,-1)
    result=np.concatenate((full,4*N+sets[:,1],5*N+sets[:,2]),1).astype("<i8")
    assert result.shape==(UPDATES,BATCH)
    assert np.all(np.bincount(result.reshape(-1))==passes)
    return result


def draws(i,j):
    return tuple(SEED+21863*i+59*j+offset for offset in (0,1))


def bank(rows,codec,n):
    names=[]
    for r in rows:
        name=r.capitalize()
        seq=codec.encode(name).ids
        if len(seq)!=3:
            continue
        targets=[name+" found the "+o+"." for o in OBJECTS]+[name+e for e in ENDS]
        if any(len(codec.encode(s).ids)>11 or codec.encode(s).ids[:3]!=seq for s in targets):
            continue
        names.append(name)
        if len(names)==n:
            break
    assert len(names)==n and len(set(names))==n
    return names


def teacher(names):
    g=Random(SEED)
    a,b,c=[],[],[]
    forms=g.sample(list(TEACH)*(N//len(TEACH)),N)
    for j,(n,frame) in enumerate(zip(names,forms,strict=True)):
        prompt=frame.format(n=n,s="something")
        question=g.choice(NEXT[0])
        assert "something" in prompt
        for k,obj in enumerate(OBJECTS):
            first=turn(prompt,0,n+" found the "+obj+".")
            last=turn(question,0,n+ENDS[k])
            a.append([first,last])
            if k==j%4:
                b.append([first,turn(g.choice(CHAT[0]),1,n)])
            if k==((j//4)%4):
                given=frame.format(n=n,s="a "+obj)
                c.append([turn(given,0,n+" found the "+obj+"."),last])
    assert (len(a),len(b),len(c))==(4*N,N,N)
    for j in range(N):
        q=a[4*j:4*j+4]
        assert len({(row[0][0],row[1][0]) for row in q})==1
        assert all(len({row[u][2] for row in q})==4 for u in (0,1))
    assert all(1<=len(z[0])<=68 and z[0].isascii() for y in a+b+c for z in y)
    return a+b+c


def independent(names):
    forms=FORMS[4:]+NEW
    assert not set(NEW)&(set(TEACH)|set(FORMS))
    data=[]
    for j,n in enumerate(names):
        h=names[j^8]
        v=(j+1)%4
        w=forms[j%len(forms)].format(n=n,s="something")
        args=dict(x=h,d=OBJECTS[v])
        row=dict(index=j*2,hero=n,salt=SEED+229,write=w,changed=h,second=v,
           check=NEXT[1][(j+j//8)%4],aside=ASIDE[1][j%2].format(**args),
           change=UPDATE[1][j%2].format(**args),read=CHAT[1][j%2],quiet=STOP[1][j%2])
        assert all(len(z)<=68 and z.isascii() for z in row.values() if isinstance(z,str))
        assert not set(re.findall("[a-z]+",w.lower()))&set(OBJECTS)
        data.append(row)
    return data


def deck(h):
    path=Path(h)/"v2books"/"edition1"/"alphabet.json"
    assert sha256(path.read_bytes()).hexdigest()==ALPHABET
    codec=Tokenizer.from_file(str(path))
    raw=fresh(191000)
    practice=bank(raw[185000:188000],codec,N)
    novel=bank(raw[188000:],codec,TRIALS)
    assert not set(practice)&set(novel)
    course=teacher(practice)
    evaluation=independent(novel)
    assert not {t[0] for row in course for t in row}&{r[key] for r in evaluation
      for key in ("write","check","read","quiet","aside","change")}
    seal=dict(course=sig(course),exam=sig(evaluation),draws=sig([draws(i,j) for i in
       (1,2,3) for j in range(TRIALS)]),options=sig([OBJECTS,ENDS]),gate=ALPHABET,
       order=[sha256(order(i).tobytes()).hexdigest() for i in (1,2,3)])
    return course,evaluation,seal

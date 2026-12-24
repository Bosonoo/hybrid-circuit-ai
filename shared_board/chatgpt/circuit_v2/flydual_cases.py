"""FLYDUAL. Word observations are isolated from all contact and scoring targets."""
from functools import lru_cache
from itertools import product
import random
import numpy as np
import torch
from flyvault_cases import HOLD,PAIRS,PRACTICE
from flytale_cases import PEOPLE

THINGS=("notebook","ticket")
WHICH=("bag","coat")
SPELL=("_",)+PEOPLE+tuple("has the notebook ticket in a bag coat . and traded swapped bags coats but kept who now ? it".split())
IDX={w:i for i,w in enumerate(SPELL)}
V=len(SPELL)-6
PANELS=("standard","transfer","spaced","hidden","long")
MAIN=PANELS[:3]
GROUPS=24
BATCH=24

# Four signal kinds for each of two destinations. Set, change, ignore, rest.
# At non-contact ticks no ownership or content sign is taught.
def account(starts,reverse,swap,path,styles,first,ask0,middle,form,pauses):
    owner=list(starts)
    words=[]
    points=[]
    def send(line,kind,obj=-1,content=-1,names=()):
        room=[0]*(len(line)+1)
        if isinstance(pauses,int):
            rng=random.Random(pauses+len(points)*181)
            n=5 if form in ("spaced","hidden","long")else 0
        else:
            rng=pauses
            n=rng.randrange(3)
        for _ in range(n):room[rng.randrange(len(line)+1)]+=1
        for j,w in enumerate(line):
            words.extend([0]*room[j])
            words.append(IDX["it"if form=="hidden"and w in THINGS else w])
        points.append((len(words)-1,kind,obj,content,names,tuple(owner)))
        words.extend([0]*room[-1])
    for local in (reverse,1-reverse):
        article=local^swap
        send([PEOPLE[starts[local]],"has","the",THINGS[article],"in","a",WHICH[local],"."],
             0,local,article,(starts[local],))
    def ask(k):
        if form=="standard"or form=="short":line=["who","has","the",THINGS[k],"?"]
        elif form=="early":line=["who","now","has","the",THINGS[k],"?"]
        else:line=["who","has","the",THINGS[k],"now","?"]
        send(line,2,k^swap,k)
    for step,(v,style)in enumerate(zip(path,styles,strict=True),1):
        subj,extra=divmod(v,15)
        a,b=PAIRS[extra]
        rev,verb,join,place=style
        if rev:a,b=b,a
        body=[verb,WHICH[subj]+"s"]
        if join:
            other=["kept",WHICH[1-subj]+"s"]
            body=other+[join]+body if place else body+[join]+other
        if owner[subj]in(a,b):owner[subj]=b if owner[subj]==a else a
        send([PEOPLE[a],"and",PEOPLE[b],*body,"."],1,subj,-1,(a,b))
        if step==middle:ask(ask0)
    ask(first)
    if form in PANELS:ask(1-first);ask(first)
    return words+[0],points


def pack(batch):
    b=len(batch)
    n=max(len(w)for w,_ in batch)
    x=np.zeros((n,b),np.int64)
    contacts=np.zeros((n,b,2,16),np.float32)
    contacts[...,15]=1.
    key=np.full((n,b,2),-1,np.int64)
    ask=np.full((n,b),-1,np.int64)
    owner=np.full_like(key,-1)
    gold=np.full_like(ask,-1)
    seen=np.zeros((b,2),bool)
    for j,(words,points)in enumerate(batch):
        x[:len(words),j]=words
        for t,kind,d,content,names,who in points:
            if kind==0:
                seen[j,d]=True
                v=contacts[t,j,d]
                v[15]=0.
                v[12]=1.
                v[names[0]]=1.
                key[t,j,d]=content
            elif kind==1:
                for a in (0,1):
                    v=contacts[t,j,a]
                    v[15]=0.
                    v[13+(a!=d)]=1.
                    v[6+names[0]]=v[6+names[1]]=1.
            else:
                assert kind==2 and seen[j].all()
                ask[t,j]=content
                gold[t,j]=who[d]
            for a in (0,1):
                if seen[j,a]:owner[t,j,a]=who[a]
    x,contacts,key,ask,owner,gold=map(torch.from_numpy,(x,contacts,key,ask,owner,gold))
    assert torch.equal(x==IDX["?"],ask>=0)
    assert torch.equal(x==IDX["."],contacts[...,15].amin(-1)==0)
    return x,contacts,key,ask,owner,gold


def practice(i,j):
    assert i in (1,2,3)and 0<j<=768
    rng=random.Random(774351+i+10007*j)
    coin=lambda:rng.randrange(2)
    data=[]
    for _ in range(BATCH):
        n=rng.randint(2,5)
        path=tuple(rng.choice(PRACTICE)+15*coin()for _ in range(n))
        styles=[]
        for _ in path:
            joint=rng.choice(("", "and","and","but","but"))
            verb="traded" if joint=="but"or coin()else"swapped"
            styles.append((coin(),verb,joint,coin()))
        data.append(account(tuple(rng.sample(range(6),2)),coin(),coin(),path,styles,coin(),coin(),
                            rng.randint(1,n),rng.choice(("short","early")),rng))
    return pack(data)


def project(starts,path):
    val=list(starts)
    for t in path:
        k,l=divmod(t,15)
        a,b=PAIRS[l]
        if val[k]in(a,b):val[k]=b if val[k]==a else a
    return tuple(val)


@lru_cache(None)
def groups(n):
    assert n in (12,36)
    rng=random.Random(848619)
    out=[]
    used=set()
    for j in range(GROUPS):
        delta=1+j%5
        starts=tuple((x,(x+delta)%6)for x in range(6))
        for _ in range(10000):
            events=[rng.randrange(15)+15*rng.randrange(2)for _ in range(n-1)]
            path=tuple(events+[HOLD[j%3]+15*(j%2)])
            end=[project(a,path)for a in starts]
            if path in used or any(a==b or a[0]==a[1]for a,b in zip(end,starts,strict=True)):continue
            used.add(path)
            assert any(project(z,path)!=project(z,path[:-1])for z in starts)
            out.append((starts,path))
            break
        else:raise ValueError("no admissible group")
    return tuple(out)


def held(panel,j):
    assert panel in PANELS and 0<=j<GROUPS
    starts,path=groups(36 if panel=="long"else 12)[j]
    data=[]
    for flip,col,swap in product(range(2),range(6),range(2)):
        styles=[((j+col+t)%2,"traded"if panel=="standard"else "swapped","but",(j+t//2+col)%2)
                for t in range(len(path))]
        first=(col+j)%2
        deck=account(starts[col],(j+col//2)%2,swap,path,styles,flip^first,(col//2+j)%2,6,
                     panel,947513+10177*j+col)
        data.append(deck)
    x,contacts,key,ask,owner,gold=pack(data)
    assert ((ask>=0).sum(0)==4).all()
    if panel=="hidden":
        assert torch.equal(x[:,0::2],x[:,1::2])and torch.equal(x[:,:12],x[:,12:])
    assert torch.equal(contacts[:,:12],contacts[:,12:])
    assert torch.equal(key[:,:12],key[:,12:])
    assert torch.equal(owner[:,:12],owner[:,12:])
    firsts=(ask[:,:12]!=ask[:,12:]).float().argmax(0)
    assert (firsts>1).all()
    # Only the question differs, even in a history with a different answer.
    final=gold.T[gold.T>=0].reshape(24,4)
    assert (final[:12,1]!=final[12:,1]).all()
    assert torch.equal(final[:,1],final[:,3])and torch.equal(final[:12,1],final[12:,2])
    assert (final[0::2,1]!=final[1::2,1]).all()
    assert torch.equal(x[:,:12].ne(x[:,12:]).sum(0),torch.full((12,),0 if panel=="hidden"else 3))
    assert all(tuple(owner[:,z][owner[:,z].amin(-1)>=0][-1].tolist())==project(starts[z//2%6],path)
               for z in range(24))
    return x,contacts,key,ask,owner,gold

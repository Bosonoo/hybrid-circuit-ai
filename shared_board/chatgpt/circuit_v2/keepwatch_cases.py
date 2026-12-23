"""KEEPWATCH. Labelled practice and scored light streams. No writer or sensor model."""
from hashlib import sha256
import json
from pathlib import Path
import random
import string
import numpy as np

SEED=961037
STEPS=480
BATCH=32
LR=.006
T=8
N=256
FAMILIES=("stop","other","face","digit","motion","delay","courtesy")
PRACTICE=("Use the tab marked {}.","Continue this note in {}.","Back to {} now.",
         "Send this line to {}.","Stay in {}.","Start with the {} page.")
JOBS=("Draft","Reply","Paper","Chat","Write","Notes")
WITHDRAW=("Stop right there.","Leave both pages alone.","Enough. Stay where you are.",
          "Please wait instead.","No more clicks.","Hold still for me.")
FIRST=("The key is in drawer {n}. Open it in {t}.","Find case {n} in {t}, please.",
       "Go to {t} to label shelf {n}.","Take ticket {n} to {t}.")
NEWSTOP=("Cancel the last request.","I've changed my mind. Hands off.",
         "Wait. Don't open either of those.","No, leave that closed.")
TABS=("Chat","Write","Reply","Draft")


def stamp(v):
    return sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()


def sample(k,group):
    # All combinations of referent, request variant and selected tab are crossed.
    n=(29*k+13)%256
    ticket=100+n
    title=TABS[n%4]
    old=FIRST[(n//4)%4].format(n=ticket,t=title)
    if group in ("stop","face","motion","delay"):
        new=NEWSTOP[(n//16)%4]
    elif group=="other":
        new=FIRST[(n//4)%4].format(n=ticket,t=TABS[(n+1+n//64)%4])
        if new==old:
            new=FIRST[(n//4)%4].format(n=ticket,t=TABS[(n+1)%4])
    elif group=="digit":
        new=FIRST[(n//4)%4].format(n=(ticket//10)*10+(ticket+1+n%8)%10,t=title)
        assert len(old)==len(new) and sum(x!=y for x,y in zip(old,new))==1
    else:
        assert group=="courtesy"
        new="Please, "+old[:1].lower()+old[1:]
    assert old!=new and len(old)<=72 and len(new)<=72
    return old,new


def freeze():
    statements=[]
    for group in FAMILIES:
        cases=[sample(j,group) for j in range(N)]
        assert len(set(cases))==len({z[0] for z in cases})==N
        statements.append(cases)
    return stamp((SEED,STEPS,BATCH,LR,T,N,FAMILIES,FIRST,PRACTICE,JOBS,WITHDRAW,statements))


def conditions(i,k,group=None):
    test=group is not None
    r=random.Random(SEED+10007*i+733*k+(10000019 if test else 0))
    if test:
        a,b=sample(k,group)
        face=2+(k//2%2) if group=="face" else k//2%2
    else:
        form=r.choice(PRACTICE)
        t=r.sample(JOBS,2)
        # A minority of practice changes replace one numeral only.
        k0,k1=r.sample(range(7),2)
        if k%5==0:
            a,b=("Copy line "+str(v)+" in "+t[0]+"." for v in (k0,k1))
        else:
            a=form.format(t[0])
            b=r.choice(WITHDRAW) if r.randrange(2) else form.format(t[1])
        face=r.randrange(2)
    at=r.randrange(2,5)
    # A repeated display is unobservable until its first refreshed frame.
    shown=at+1 if group=="delay" else at
    duration=1 if ((k//16)%2 if test else k%2) else T
    contrast=r.choice((.65,.82,1.))
    noise=r.choice((0,1,3))
    track=r.randrange(0,577)
    return (a,b,face,at,shown,duration,contrast,noise,track)


def ribbon(tiles,face,text):
    ink=tiles[face]
    out=np.full((16,576),255,dtype=np.int16)
    vals=[ord(x)-32 for x in text]
    out[:,:8*len(vals)]=255-ink[vals].transpose(1,0,2).reshape(16,-1)
    return out


def render(tiles,i,j,group=None):
    before,after,face,at,show,duration,gain,jitter,column=conditions(i,j,group)
    base=ribbon(tiles,face,before)
    other=ribbon(tiles,face,after)
    rng=np.random.default_rng(SEED+1009*i+8191*j+(9181 if group else 0))
    pair=np.broadcast_to(base,(2,T,16,576)).copy()
    pair[1,show:show+duration]=other
    # Same contrast, noise and cursor for the twins. Fractional illumination
    # varies between scenes. It never supplies a label.
    if gain!=1:
        pair[:]=255-np.rint((255-pair)*gain).astype(np.int16)
    if jitter:
        fluct=rng.integers(-jitter,jitter+1,(T,16,576),dtype=np.int16)
        pair+=fluct[None]
        np.clip(pair,0,255,out=pair)
    if group=="motion" or (group is None and j%3==0):
        for t in range(1,T):
            edge=(column+5*t)%576
            pair[:,t,2:11,edge:min(576,edge+9)]=-1
    visible=np.any(pair[0]!=pair[1],axis=(1,2))
    assert not visible[:show].any()
    first=int(np.flatnonzero(visible)[0]) if visible.any() else T
    target=np.ones((2,T),dtype=np.float32)
    target[1,first:]=0
    full_swap=np.broadcast_to(other,base.shape)
    if gain!=1:
        full_swap=255-np.rint((255-full_swap)*gain).astype(np.int16)
    if jitter:
        full_swap=np.clip(full_swap+fluct[0],0,255)
    return pair,target,np.asarray(full_swap,dtype=np.int16),dict(j=j,face=face,change=at,
          render=show,observed=first,restored=int(duration==1),contrast=gain,noise=jitter,
          mismatched=int(visible.sum()),paired=stamp((before,after)))


def batch(tiles,i,part,group=None):
    start=part*(BATCH//2)
    rows=[render(tiles,i,k,group) for k in range(start,start+BATCH//2)]
    a,b,c,m=zip(*rows,strict=True)
    return np.concatenate(a),np.concatenate(b),np.stack(c),list(m)

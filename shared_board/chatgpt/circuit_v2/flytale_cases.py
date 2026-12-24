"""FLYTALE. Generate the words separately from the examiner's ownership ledger."""
import random
import numpy as np
import torch
from flyvault_cases import HOLD, PAIRS, PRACTICE, build

PEOPLE=("Ada","Leo","Mira","Pia","Tao","Nico")
WORDS=("_",)+PEOPLE+tuple("and has the notebook in a bag . traded swapped bags coats but kept who it now ?".split())
W={w:j for j,w in enumerate(WORDS)}
ALPHABET=len(WORDS)-6    # name, then regular words. Blank has no active word.
PANELS=("familiar","contrast","reword","combined","pause","far","opposite","canonical")
PRIMARY=PANELS[:5]
PAIRED=PANELS[-2:]
KIND=("open","bags","coats","none")
ASK=("who has the notebook ?","who has it ?","who has the notebook now ?","who has it now ?")


def trade(v,l,r,variant):
    exchange="swapped" if variant in ("simple2","combined")else"traded"
    moved,kept=("bags","coats") if v<15 else ("coats","bags")
    t=[PEOPLE[l],"and",PEOPLE[r]]
    if variant in ("simple","simple2","familiar"):
        t.extend([exchange,moved])
    elif variant in ("reword","combined"):
        t.extend(["kept",kept,"but",exchange,moved])
    else:
        assert variant in ("contrast","pause","opposite","canonical","far")
        t.extend([exchange,moved,"but","kept",kept])
    return t+["."]


def account(owner,events,panel,turn,rng=None):
    """Only stream contains observations. Slots used in scoring remain private."""
    stream=[]
    slots=[]
    scores=[]
    def say(words,point=False):
        if rng is not None:stream.extend([0]*rng.randrange(3))
        for k,w in enumerate(words):
            if panel=="pause" and k in (1,4,7):
                stream.extend([0]*(3 if k==4 else 1))
            stream.append(W[w])
        if point:slots.append(len(stream)-1)
    say([PEOPLE[owner]]+"has the notebook in a bag .".split(),True)
    scores.append(owner)
    for j,v in enumerate(events):
        a,b=PAIRS[v%15]
        variant=panel if rng is None else rng.choice(("simple","simple2","contrast"))
        if (rng.randrange(2) if rng is not None else (j+turn)%2):a,b=b,a
        visible=v%15 if panel=="canonical"and j+1==len(events) else v
        say(trade(visible,a,b,variant),True)
        if v<15 and owner in (a,b):owner=b if owner==a else a
        scores.append(owner)
    q=rng.randrange(3)if rng is not None else (0 if panel=="familiar"else 3)
    say(ASK[q].split())
    stream.append(0)
    ends=slots[:-1]+[len(stream)-1]
    return stream,slots,scores,ends


def arrange(starts,paths,panel,turns,rng=None):
    data=[account(k,path,panel,turn,rng)for k,path,turn in zip(starts,paths,turns)]
    L=max(len(a[0])for a in data)
    b=len(data)
    x=np.zeros((L,b),dtype=np.int64)
    yy=np.zeros((L,b,16),dtype=np.float32)
    yy[:,:,15]=1.
    for k,(stream,_,_,_) in enumerate(data):x[:len(stream),k]=stream
    dots,y,ends=[np.asarray(col,dtype=np.int64).T.copy()for col in list(zip(*data))[1:]]
    idx=np.arange(b)
    yy[dots,idx,15]=0
    yy[dots[0],idx,starts]=1
    yy[dots[0],idx,12]=1
    ev=np.asarray(paths).T
    left,right=np.asarray(PAIRS)[ev%15].transpose(2,0,1)
    yy[dots[1:],idx,left+6]=1
    yy[dots[1:],idx,right+6]=1
    yy[dots[1:],idx,13+(ev>=15).astype(int)]=1
    assert np.array_equal(x==W["."],yy[:,:,15]==0)
    if rng is None:assert (ends[-1]==L-1).all()
    return tuple(torch.from_numpy(q)for q in (x,yy,y,ends,dots))


def batch(i,j):
    r=random.Random(782137+i*909777+j)
    paths=[tuple(r.choice(PRACTICE)+15*r.randrange(2)for _ in range(3))for k in range(32)]
    return arrange([r.randrange(6)for k in paths],paths,"fit",[0]*32,r)[:2]


def blocks(panel,n=4):
    assert panel in PANELS
    long=panel=="far"
    pairs=panel in PAIRED
    deck=build(96 if long else 12)[:24 if pairs else 48]
    for a in range(0,len(deck),n):
        paths=[]
        turns=[]
        for j,(p,q,_,_)in enumerate(deck[a:a+n],a):
            if pairs:
                p=p[:-1]+(p[-1]%15,)
                q=p[:-1]+(p[-1]+15,)
            for path in (p,q):
                paths.extend([path]*6)
                turns.extend([j]*6)
        yield arrange(list(range(6))*(len(paths)//6),paths,panel,turns)


def verify():
    assert len(W)==len(WORDS)and len(PRACTICE)==12 and len(HOLD)==3
    a,b=batch(1,1)
    assert all((a==v).any()for v in W.values())
    for name in PANELS:
        x,r,y,e,d=next(blocks(name))
        assert (x[d,torch.arange(x.size(1))]==W["."]).all()
        assert (r.sum(-1)>0).all() and y.shape==d.shape==e.shape
        pair=y[-1].reshape(-1,2,6)
        assert ((pair[:,0]!=pair[:,1]).sum(-1)==(2 if name in PAIRED else 3)).all()
        if name in PAIRED:
            t=x.view(len(x),-1,2,6)
            assert ((t[:,:,0]!=t[:,:,1]).sum(0)==(0 if name=="canonical" else 2)).all()
            assert torch.equal(t[:,:,0].sort(0).values,t[:,:,1].sort(0).values)
    return True

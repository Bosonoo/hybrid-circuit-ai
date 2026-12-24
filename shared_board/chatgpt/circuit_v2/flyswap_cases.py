"""FLYSWAP. Hidden permutation and public events. Paired counterfactual panels."""
import itertools
import functools
import random
import numpy as np
import torch

PEOPLE=6
PAIRS=list(itertools.combinations(range(6),2))
HIDDEN={PAIRS.index(u) for u in [(0,1),(2,4),(3,5)]}
KNOWN=tuple(sorted(set(range(15))-HIDDEN))
PANELS=("known","transfer","blank","six","one","imagine")


def plans(held):
    source=[]
    for a,b in itertools.combinations(range(15),2):
        if int(a in HIDDEN)+int(b in HIDDEN)!=int(held):continue
        if len(set(PAIRS[a])&set(PAIRS[b]))!=1:continue
        for c in KNOWN:
            if c in (a,b):continue
            for j in range(3):
                u=[a,b]
                v=[b,a]
                u.insert(j,15+c)
                v.insert(j,15+c)
                source.append((tuple(u),tuple(v)))
    return source


@functools.lru_cache(None)
def pools():
    r=random.Random(491033)
    first=plans(False)
    other=plans(True)
    r.shuffle(first)
    r.shuffle(other)
    # Use only unpractised combinations, in both orders.
    known=first[:128]
    transfer=other[:128]
    train=[y for x in first[128:] for y in x]
    assert not set(train)&{a for v in known+transfer for a in v}
    longer=[]
    for u,v in transfer:
        prefix=tuple(r.sample(KNOWN,3))
        longer.append((prefix+u,prefix+v))
    return train,dict(known=known,transfer=transfer,blank=transfer,six=longer,
        one=[[(k,)] for k in range(15)],imagine=[[(15+k,)] for k in range(15)])


def streams(start,events,gap=0):
    """Only x enters the learner. y and end positions belong to the scorer."""
    n=len(start)
    people=np.asarray(start,dtype=np.int64).copy()
    events=np.asarray(events,dtype=int)
    length=events.shape[1]
    x=np.zeros(((length+1)*4+gap,n,16),np.float32)
    x[:,:,15]=1
    labels=[]
    ends=[]
    idx=np.arange(n)
    for j in range(length+1):
        t=4*j+(gap if j==length else 0)
        word=x[t]
        word[:,15]=0
        if j==0:
            word[idx,people]=1
            word[:,12]=1
        else:
            event=events[:,j-1]
            a,b=np.array(PAIRS)[event%15].T
            real=event<15
            word[idx,a+6]=1
            word[idx,b+6]=1
            word[idx,13+(~real).astype(int)]=1
            people=np.where(real&(people==a),b,np.where(real&(people==b),a,people))
        x[t+1:t+3]=word
        labels.append(people.copy())
        ends.append(t+3)
    return torch.from_numpy(x),torch.as_tensor(np.array(labels)),ends


def training(seed,j):
    rows=pools()[0]
    rng=np.random.default_rng(918751+10007*seed+j)
    start=rng.integers(6,size=32)
    events=[rows[a] for a in rng.integers(len(rows),size=32)]
    return streams(start,events)


def panel(name):
    groups=pools()[1][name]
    opening=[]
    switched=[]
    for pair in groups:
        for order in pair:
            opening.extend(range(6))
            switched.extend([order]*6)
    return streams(opening,switched,8 if name=="blank" else 0)


def check():
    train,test=pools()
    assert len(set(train))==len(train)
    assert all(z%15 in KNOWN for v in train for z in v)
    for n in PANELS:
        x,y,ends=panel(n)
        assert torch.equal(x[:,:,12:].sum(-1),torch.ones_like(x[:,:,0]))
        assert x.shape[1]==(90 if n in ("one","imagine") else 1536)
        assert torch.equal(y[-1].view(-1,6).sort(-1).values,y[0].view(-1,6))
        assert torch.equal(x[4:,::6].repeat_interleave(6,1),x[4:])
        assert not x[4:,:,:6].any()
        assert torch.equal(x[:3,:,:6].argmax(-1),y[0].expand(3,-1))
        if n in ("known","transfer","blank","six"):
            end=y[-1].view(-1,2,6)
            assert ((end[:,0]!=end[:,1]).sum(-1)==3).all()
            for u,v in test[n]:
                assert sorted(u)==sorted(v)
                assert sum(z%15 in HIDDEN for z in u)==int(n!="known")
        if n=="imagine":assert torch.equal(y[-1],y[0])
        if n=="one":assert int((y[-1]!=y[0]).sum())==30
    x,y,t=panel("transfer")
    a,b,u=panel("blank")
    assert torch.equal(y,b)
    assert torch.equal(torch.cat((a[:12],a[20:])),x)
    return len(train)

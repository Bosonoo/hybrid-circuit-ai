"""Generate held histories by algorithm only. The endpoint never enters the observation."""
import random,itertools
from functools import lru_cache

PAIRS=list(itertools.combinations(range(6),2))
HOLD=tuple(PAIRS.index(p)for p in ((0,1),(2,4),(3,5)))
PRACTICE=[x for x in range(15)if x not in HOLD]
OLD=("transfer","six","single","double","merged","noise","mixed","reverse","longpause")
RHYTHM=("regular","vary","back","waver")
NEW=tuple(s+t for s in ("brief","far")for t in RHYTHM)
PANELS=OLD+NEW
REORDER=(3,0,5,2,1,4)


@lru_cache(None)
def build(n):
    assert n in (12,96)
    r=random.Random({12:981211,96:302851}[n])
    out=[]
    seen=set()
    while len(out)<48:
        a,b=r.choice(HOLD),r.choice(PRACTICE)
        if not set(PAIRS[a])&set(PAIRS[b]):continue
        d=r.choice([v for v in HOLD if v!=a])
        c=r.choice([v for v in PRACTICE if v!=b])
        order=list(range(4))
        r.shuffle(order)
        arr=[a,b,c+15,d+15]
        one=tuple(arr[j]for j in order)
        two=tuple([b,a,c+15,d+15][j]for j in order)
        if {one,two}&seen:continue
        seen.update((one,two))
        front=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(n-4))
        u=list(range(1,9))*((n+7)//8)
        r.shuffle(u)
        gap=list(range(1,5))*(n//4)
        r.shuffle(gap)
        out.append((front+one,front+two,tuple(u[:n]),tuple(gap)))
    assert len(seen)==96
    return out


def plan(name):
    assert name in NEW
    n=12 if name.startswith("brief")else 96
    mode=name[5:]if n==12 else name[3:]
    out=[]
    for left,right,u,v in build(n):
        if mode=="regular":u=(3,)*n
        if mode=="back":u=u[::-1]
        if mode!="waver":v=(1,)*n
        out.append((left,right,(3,)+u,(1,)+v))
    return out


@lru_cache(None)
def panel(name):
    import torch
    from flyonset_cases import get,streams
    if name in OLD:return get(name)
    deck=plan(name)
    x,y,_=streams(list(range(6))*96,[a for p in deck for a in p[:2]for _ in range(6)])
    u,v=[torch.tensor([q[j]for q in deck]).T.repeat_interleave(12,1)for j in (2,3)]
    end=(u+v).cumsum(0)-1
    now=torch.arange(int(end.max())+1)[:,None].expand(-1,x.size(1))
    idx=torch.arange(x.size(1))[None,:]
    pos=torch.searchsorted(end.T.contiguous(),now.T.contiguous()).T.clamp_max(len(end)-1)
    blank=now>end[pos,idx]-v[pos,idx]
    start=end[pos,idx]-v[pos,idx]-u[pos,idx]+1
    light=x[4*pos+3*blank.long(),idx]
    if name.endswith("waver"):
        weak=(now-start).remainder(2).bool()
        light[...,6:12]*=torch.where(weak,.96,1.)[...,None]
    assert torch.equal(light[end,idx],x[3::4])
    assert torch.equal(light[end-u-v+1,idx],x[::4])
    assert torch.equal(light[...,15].bool(),blank)
    assert (y[-1].view(-1,2,6).diff(dim=1)!=0).sum()==48*3
    return light,y,end

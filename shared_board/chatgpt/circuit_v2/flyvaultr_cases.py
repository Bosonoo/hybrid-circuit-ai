"""FLYVAULTR. Identical transfers and timings, varying participant strength."""
import random
from functools import lru_cache
import flyvault_cases as old
from flyvault_cases import PAIRS,PRACTICE,HOLD,REORDER

NEW=("clear","flicker","reverseweak","randomweak")
PANELS=old.PANELS+NEW
MODES=("parent","early","late")


@lru_cache(None)
def fresh():
    r=random.Random(3429483)
    # Use neither order from either old test. Also reject any suffix reused here.
    seen={s[-4:] for n in (12,96)for u in old.build(n)for s in u[:2]}
    out=[]
    while len(out)<48:
        a,b=r.choice(HOLD),r.choice(PRACTICE)
        if not set(PAIRS[a])&set(PAIRS[b]):continue
        c=r.choice([q for q in PRACTICE if q!=b])
        d=r.choice([q for q in HOLD if q!=a])
        order=list(range(4))
        r.shuffle(order)
        x,y=(tuple(v[j]for j in order)for v in ([a,b,c+15,d+15],[b,a,c+15,d+15]))
        if {x,y}&seen:continue
        seen.update((x,y))
        prior=tuple(r.randrange(15)+15*int(r.randrange(3)==0)for _ in range(92))
        u,v=list(range(1,9))*12,list(range(1,5))*24
        r.shuffle(u)
        r.shuffle(v)
        out.append((prior+x,prior+y,tuple(u),tuple(v)))
    return out


def practice(i,j,method):
    import torch
    import numpy as np
    from flysettler_cases import training
    assert method in MODES
    x,y,e=training(i,j,"varied")
    if method=="parent":return x,y,e
    r=np.random.default_rng(840323+i*44771+j)
    at=e[1:]-int(method=="early")-1
    k=torch.arange(x.size(1))
    scales=torch.as_tensor(np.where(r.integers(2,size=(3,32,1))==1,
                   r.choice([.90,.94,.98],size=(3,32,6)),1.),dtype=x.dtype)
    out=x.clone()
    out[at,k,6:12]=x[at,k,6:12]*scales
    assert torch.equal(out>.5,x>.5)and torch.equal(out[at,k,6:12]>0,x[at,k,6:12]>0)
    return out,y,e


@lru_cache(None)
def panel(name):
    if name in old.PANELS:return old.panel(name)
    import torch
    import numpy as np
    from flyswap_cases import streams
    assert name in NEW
    deck=fresh()
    n=48*12
    x,y,_=streams(list(range(6))*96,[a for p in deck for a in p[:2]for _ in range(6)])
    reverse=name=="reverseweak"
    width,gap=[torch.tensor([[3 if k==2 else 1]+list(q[k][::-1]if reverse else q[k])
                   for q in deck]).T.repeat_interleave(12,1) for k in (2,3)]
    end=(width+gap).cumsum(0)-1
    tick=torch.arange(int(end.max())+1)[:,None].expand(-1,n)
    idx=torch.arange(n)[None,:]
    which=torch.searchsorted(end.T.contiguous(),tick.T.contiguous()).T
    last=end[which,idx]-gap[which,idx]
    blank=tick>last
    onset=last-width[which,idx]+1
    view=x[4*which+3*blank.long(),idx]
    raw=view.clone()
    if name=="flicker":
        view[...,6:12]*=torch.where((tick-onset).remainder(2)[...,None].bool(),.96,1.)
    elif name in ("reverseweak","randomweak"):
        # Index by group and event, then by the left/right position inside a
        # two-point stimulus. No dependence on the current owner or truth.
        r=np.random.default_rng(7741871)
        pick=r.integers(2,size=(96,48,1))==1
        level=torch.as_tensor(np.where(pick,r.choice([.92,.97],size=(96,48,2)),1.),
                              dtype=x.dtype).repeat_interleave(12,1)
        at=(end-gap)[1:]
        if not reverse:
            offset=torch.as_tensor(r.integers(width[1:,::12].numpy())).repeat_interleave(12,1)
            at=at-offset
        exp=view[at,idx,6:12]
        assert (exp.sum(-1)==2).all()
        view[at,idx,6:12]=exp*level.gather(-1,(exp.cumsum(-1)-1).long().clamp_min(0))
    assert torch.equal(raw.bool(),view>.5) and torch.equal(view[end,idx],x[3::4])
    assert (y[-1].view(-1,2,6).diff(dim=1)!=0).sum()==48*3
    return view,y,end


def verify():
    import torch
    assert len(fresh())==48
    for n in NEW:
        x,y,e=panel(n)
        assert y.shape==e.shape==(97,576)
        assert x.shape[:2]==(676,576)
    p=panel("clear")
    for k in NEW[1:]:
        x,y,e=panel(k)
        assert torch.equal(y,p[1])
        if k!="reverseweak":assert torch.equal(x>.5,p[0]>.5)
    for k in NEW[-2:]:
        x,y,e=panel(k)
        values=x[...,6:12]
        dim=values[(values>0)&(values<1)].sort().values
        if k=="reverseweak":amount=dim
        else:assert torch.equal(amount,dim)

"""FLYSETTLER. Event duration study. No clock, countdown or end target in the transition."""
import itertools,random
from functools import lru_cache
import numpy as np
import torch
from flysettle_cases import c,cases as old_cases,panel as old_panel

EARLIER=("transfer","blank","six","new48","rest","slow")
NOVEL=("three","four","five","sixpulse","mixed","reverse")
PANELS=EARLIER+NOVEL
DURATIONS=tuple(itertools.permutations((3,4,5)))


@lru_cache(None)
def fresh():
    order=random.Random(491033)
    known=c.plans(False)
    hidden=c.plans(True)
    order.shuffle(known)
    order.shuffle(hidden)
    rng=random.Random(2297933)
    extra=[]
    for a,b in hidden[576:704]:
        part=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0)for _ in range(45))
        extra.append((part+a,part+b))
    assert len(extra)==128
    return extra


@lru_cache(None)
def rhythms():
    rng=random.Random(757381)
    out=[]
    for j in range(128):
        v=[3,4,5]*16
        rng.shuffle(v)
        out.append(tuple(v))
    return out


def timeline(x,widths):
    """Expand visible ticks, preserving the one idle sample after each event."""
    batch=x.size(1)
    assert widths.shape==(len(x)//4-1,batch)
    active=torch.cat([torch.full((1,batch),3,dtype=torch.long),widths],0)
    e=(active+1).cumsum(0)-1
    assert e[-1].min()==e[-1].max()
    cols=torch.arange(batch)[None,:]
    t=torch.arange(int(e[-1,0])+1)[:,None].expand(-1,batch)
    b=torch.searchsorted(e.T.contiguous(),t.T.contiguous()).T
    blank=(t==e[b,cols])
    ix=4*b+3*blank.long()
    u=x[ix,cols]
    assert torch.equal(u[e,cols],x[3::4])and torch.equal(u[e-1,cols],x[::4])
    assert torch.equal(u[...,15]==1,blank)
    return u,e


def training(i,j,method):
    x,y,w=c.training(i,j)
    if method=="fixed":widths=torch.full((3,32),4,dtype=torch.long)
    elif method=="varied":
        rng=np.random.default_rng(309577+5101*i+j)
        widths=torch.as_tensor(np.array(DURATIONS,np.int64)[rng.integers(6,size=32)].T.copy())
    else:raise ValueError(method)
    frames,e=timeline(x,widths)
    assert len(frames)==19 and e.shape==y.shape
    return frames,y,e


def panel(n):
    if n in EARLIER:
        x,y,e=old_panel(n)
        return x,y,torch.tensor(e)[:,None].expand(-1,x.size(1))
    assert n in NOVEL
    seq=[s for pair in fresh()for s in pair for _ in range(6)]
    x,y,_=c.streams(list(range(6))*256,seq)
    if n in ("mixed","reverse"):
        widths=torch.tensor(rhythms()).T.repeat_interleave(12,1)
        if n=="reverse":widths=widths.flip(0)
    else:widths=torch.full((48,1536),3+NOVEL.index(n),dtype=torch.long)
    u,e=timeline(x,widths)
    return u,y,e


def verify():
    cases=fresh()
    end={s[-3:]for pair in cases for s in pair}
    assert len(end)==256 and not end&set(c.pools()[0])
    from flysettle_cases import reserved
    previous={s[-3:] for v in [reserved.prior("transfer"),reserved.prior("long"),reserved.prior("fresh"),
                                reserved.cases("fresh"),old_cases("new24")] for pair in v for s in pair}
    assert not end&previous and len(previous)==1152
    assert len(set(rhythms()))==128
    x,t,e=panel("three")
    assert torch.equal(torch.tensor([4*j+3 for j in range(49)]),e[:,0])
    idx=torch.arange(1536)
    for n in NOVEL:
        y,q,f=panel(n)
        assert torch.equal(q,t) and torch.equal(y[f-1,idx],x[e-1,idx])
        assert (f[:,::12].repeat_interleave(12,1)==f).all()
        assert torch.equal(y[4:,::6].repeat_interleave(6,1),y[4:])
        if n in ("mixed","reverse","four"):assert len(y)==244
    for i in (1,2,3):
        x,y,p=c.training(i,117)
        fix,ty,te=training(i,117,"fixed")
        alt,ay,ae=training(i,117,"varied")
        assert torch.equal(ty,y) and torch.equal(ay,y) and not torch.equal(te,ae)
        assert torch.equal(fix[te-1,torch.arange(32)],x[::4])
        assert torch.equal(alt[ae-1,torch.arange(32)],x[::4])
        assert torch.equal((ae.diff(dim=0)-1).sort(0).values,torch.tensor([[3],[4],[5]]).expand(3,32))
    return len(end)

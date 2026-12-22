"""One additional bounded record of evidence that a page may have gone stale.

All teacher decisions live in practice or examination. No question type, page or
branch name enters the deployed contact. A fresh state starts below threshold.
"""
from functools import lru_cache
import numpy as np

N=4096
WIDTH=16
SEED=6110301
KEEP=.65
RIDGE=1.
FIT=("ordered","sorted","counts","shuffled")
ALL=(*FIT,"none","label","exchange")


@lru_cache
def rails():
    w=np.random.default_rng(SEED).choice([-1.,1.],size=(N,WIDTH))
    w.setflags(write=False)
    return w


def terms(seq,mode):
    u=np.zeros(WIDTH)
    ions=rails()
    for k in sorted(seq) if mode=="sorted" else seq:
        assert 8<=k<N
        yield k,np.concatenate(([1.],u))
        if mode!="counts":
            u=KEEP*u+(1.-KEEP)*ions[k]


def normal(seq):
    return np.sqrt(max(1,len(seq)))


def fit(lines,mode):
    assert mode in FIT and len(lines)>0
    keys=sorted({k for ids,_ in lines for k in ids})
    m={k:j for j,k in enumerate(keys)}
    y=np.asarray([v for _,v in lines],dtype=np.float64)
    if mode=="shuffled":
        y=y[np.random.default_rng(SEED+1).permutation(len(y))]
    x=np.zeros((len(lines),len(keys),WIDTH+1))
    for j,(ids,_) in enumerate(lines):
        for k,u in terms(ids,mode):
            x[j,m[k]]+=u
        x[j]/=normal(ids)
    x=x.reshape(len(lines),-1)
    centre=x.mean(0)
    x-=centre
    raw=x.T@np.linalg.solve(x@x.T+RIDGE*np.eye(len(lines)),y-y.mean())
    return dict(mode=mode,keys=keys,active=raw.reshape(len(keys),WIDTH+1).tolist(),
                bias=float(y.mean()-centre@raw))


class Charge:
    def __init__(self,spec):
        self.w=np.zeros((N,1+WIDTH))
        self.w[spec["keys"]]=spec["active"]
        self.bias=spec["bias"]
        self.mode=spec["mode"]

    def drive(self,ids):
        if not len(ids):
            return -1.
        current=sum(float(self.w[k]@u) for k,u in terms(ids,self.mode))
        return float(np.tanh(self.bias+current/normal(ids)))

    def listen(self,state,owner):
        """Silence is a hold. A repeated observation cannot accumulate evidence."""
        assert len(owner)==len(state)
        return np.maximum(state,np.array([self.drive(seq) for seq in owner]))


def initial(n):
    return np.full(n,-1.)


def permission(level,held):
    """Positive held evidence can only inhibit the existing choice."""
    return (np.asarray(level)>0.)&(np.asarray(held)<=0.)


def contact(writer,stage,x,signals,latest,weight,state,open_page):
    import torch
    import flyleaf_cell as first
    obs,steps=first.preview(writer,stage)
    guess=first.signature(signals,[r["text"] for r in obs])
    level,similar=first.current(x.numpy(),latest,guess,weight)
    take=permission(level,state)
    trial=writer.admit(stage,torch.from_numpy(take),open_page)
    return trial,level,similar,obs,steps,take

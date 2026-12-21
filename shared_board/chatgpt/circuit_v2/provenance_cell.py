"""One decision before any file light. The answer circuit is frozen."""
from pathlib import Path
import sys
import random
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marginalia_cell import FEATURES,COST,project as former
from provenance_cases import (SEED,BRANCHES,N,TRAIN,MODES,ROUTES,DRAWS,signature)

RIDGE=16.
LAG=.5
D=128
BASE=len(FEATURES)
SIZE=BASE+2*D
BODIES=("short","current","slow","flipped")
PICK={"short":0,"current":1,"slow":2,"flipped":2}
CERT=slice(2,BASE)


def memory(state):
    owner=state[-1][0]
    assert owner.shape==(N,D) and torch.isfinite(owner).all()
    return owner


def update(old,state):
    owner=memory(state)
    if old is None:
        old=torch.zeros_like(owner)
    assert old.shape==owner.shape
    return LAG*old+(1.-LAG)*owner


def proposed(writer,state,slow,message):
    short,stage=writer.proposed(state,[message]*N)
    assert short.shape==(N,BASE)
    obs=torch.cat((short,memory(stage[1]).double(),slow.double()),1)
    assert obs.shape==(N,SIZE) and torch.isfinite(obs).all()
    return obs,stage


def select(x,k):
    assert x.ndim==2 and x.shape[1]==SIZE and x.dtype==torch.float64
    part=PICK[k]
    if not part:
        return x[:,:BASE]
    return torch.cat((x[:,:BASE],x[:,BASE+(part-1)*D:BASE+part*D]),1)


def train(x,y):
    """Single new linear output, with normalization folded into its weights."""
    assert x.dtype==torch.float64 and y.shape==(len(x),) and len(x)>0
    centre=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-5)
    v=(x-centre)/sd
    target=y.double()-COST
    weights=torch.linalg.solve(v.T@v+RIDGE*torch.eye(v.shape[1],dtype=v.dtype),v.T@(target-target.mean()))
    weights=weights/sd
    intercept=target.mean()-centre.dot(weights)
    assert torch.isfinite(weights).all() and torch.isfinite(intercept)
    return [*weights.tolist(),float(intercept)]


def apply(x,w):
    assert x.shape[1]+1==len(w)
    # Keep the same summation order in per-panel and combined audits.
    signal=(x*x.new_tensor(w[:-1])).sum(-1)+w[-1]
    assert torch.isfinite(signal).all()
    return signal


def shift(keys,i):
    twins={}
    for n,key in enumerate(keys):
        assert key not in twins
        twins[key]=n
    assert len(keys)==len(MODES)*N*len(DRAWS)*len(TRAIN)*len(BRANCHES)
    g=random.Random(SEED+237*i)
    result=list(range(len(keys)))
    for p in MODES:
        for d in DRAWS:
            for f in TRAIN:
                for j in range(N):
                    a,b=[twins[p,d,f,side,j] for side in BRANCHES]
                    if g.randrange(2):
                        result[a],result[b]=b,a
    assert sorted(result)==list(range(len(keys)))
    return result


def fit(keys,x,y,i):
    order=shift(keys,i)
    flips=x.clone()
    flips[:,BASE+D:]=x[order,BASE+D:]
    return dict(weights={k:train(select(flips if k=="flipped" else x,k),y) for k in BODIES},
                costs=COST,penalty=RIDGE,permutation=signature(order),
                changes=sum(k!=v for k,v in enumerate(order)))


def compute(obs,weights,old,other=None):
    """An optional twin is for examiner ablations only. Voluntary slow has no twin input."""
    scores={"direct":obs.new_full((N,),-1.),"own":obs.new_ones(N),
            "former":former(select(obs,"short"),old)}
    for k in BODIES:
        scores[k]=apply(select(obs,k),weights[k])
    if other is not None:
        for k,cols in (("swap",slice(BASE+D,None)),("certainty",CERT)):
            changed=obs.clone()
            changed[:,cols]=other[:,cols]
            scores[k]=apply(select(changed,"slow"),weights["slow"])
        assert tuple(scores)==ROUTES
    return scores


def decision(writer,stage,obs,weight,getter):
    z=apply(select(obs,"slow"),weight)
    return z,writer.admit(stage,z>0.,getter)

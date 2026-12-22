"""VALIDITY. Fit the existing signed edit veto with paired residuals.

Every arm uses exactly the same ordered or count-only transition at use.
Pair construction is confined to fitting. No pair index enters the reader.
"""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleafr_cell as rail
import validity_cases as task

KINDS=("ordered","coupled","deranged","counts")
PAIRS=192
NAMES=6


def pairing(mode):
    assert mode in KINDS
    left=np.arange(0,2*PAIRS,2)
    right=left+1
    if mode=="deranged":
        g=np.random.default_rng(task.SEED)
        for j in range(NAMES):
            local=right[j::NAMES]
            # Random derangement among examples of the same name.
            while True:
                other=g.permutation(local)
                if np.all(other!=local):
                    break
            local[:]=other
        assert np.all(right!=left+1)
    assert sorted(right)==list(range(1,2*PAIRS,2))
    assert np.array_equal(left//2%NAMES,right//2%NAMES)
    return left,right


def solve(x,y,left,right,scale,penalty):
    # Minimise ||r||^2 + scale ||D r||^2 + penalty ||w||^2,
    # D has one +1 and one -1 per disjoint pair. D 1 = 0 and DD' = 2 I.
    # Thus (I + scale D'D)^(-1) = I - scale D'D/(1+2 scale).
    n=len(y)
    assert x.shape[0]==n and len(left)==len(right)
    assert len(np.unique(np.r_[left,right]))==len(left)+len(right)
    assert scale>=0 and penalty>0
    mu=x.mean(0)
    z=x-mu
    q=np.eye(n)
    r=scale/(1+2*scale)
    q[left,left]-=r
    q[right,right]-=r
    q[left,right]+=r
    q[right,left]+=r
    w=z.T@np.linalg.solve(z@z.T+penalty*q,y-y.mean())
    bias=float(y.mean()-mu@w)
    error=x@w+bias-y
    delta=(error[left]-error[right])*scale
    error[left]+=delta
    error[right]-=delta
    assert abs(error.sum())<1.e-7 and np.max(np.abs(x.T@error+penalty*w))<1.e-7
    return w,bias


def fit(lines,method):
    assert len(lines)==480
    left,right=pairing(method)
    scale=0. if method=="ordered" else task.CONTRAST
    y=np.asarray([v for _,v in lines],np.float64)
    assert (y[left]==1).all() and (y[right]==-1).all() and (y[384:]==-1).all()
    mode="counts" if method=="counts" else "ordered"
    keys=sorted(set(k for text,_ in lines for k in text))
    loc={k:j for j,k in enumerate(keys)}
    x=np.zeros((len(lines),len(keys),rail.WIDTH+1))
    for j,(tokens,_) in enumerate(lines):
        for k,h in rail.terms(tokens,mode):
            x[j,loc[k]]+=h
        x[j]/=rail.normal(tokens)
    x=x.reshape(len(lines),-1)
    w,bias=solve(x,y,left,right,scale,rail.RIDGE)
    spec=dict(mode=mode,keys=keys,active=w.reshape(len(keys),rail.WIDTH+1).tolist(),bias=bias)
    if method=="ordered":
        before=rail.fit(lines,mode)
        assert (keys==before["keys"] and abs(before["bias"]-bias)<1.e-9 and
                np.allclose(before["active"],spec["active"],rtol=0,atol=1.e-9))
    return spec

"""Examiner-only maximin spelling test for a single convex read.

Each row of D is the vector of score differences against one rival glyph.
Any distribution q across the memory rows supplies a genuine lower bound
min(D @ q). Any distribution p across glyph rivals supplies a genuine upper
bound max(p @ D). We require both witnesses for every reported interval.
"""
import numpy as np

EPS=1.e-5
TOL=1.e-6
N=7
A=27
KEYS=32
GAIN=12.


def margin_matrix(bank,answer):
    b=np.asarray(bank,dtype=np.float64)
    a=np.asarray(answer,dtype=np.int64)
    if b.ndim!=2 or b.shape[0]!=KEYS or b.shape[1]<N*A or a.shape!=(N,):
        raise ValueError("shape")
    if not np.isfinite(b).all() or not np.logical_and(a>=0,a<A).all() or 26 not in a:
        raise ValueError("invalid target or bank")
    steps=np.flatnonzero(a==26)[0]+1
    z=GAIN*b[:,:N*A].reshape(KEYS,N,A).transpose(1,2,0)[:steps]
    label=a[:steps]
    differences=z[np.arange(steps),label,None,:]-z
    return differences[label[:,None]!=np.arange(A)]


def weights(v):
    # Bounds are recomputed on the original D, so clipping infinitesimal
    # negatives cannot produce a false optimality certificate.
    u=np.maximum(v,0.)
    if not np.isfinite(u).all() or u.sum()<=0.:
        raise ArithmeticError("invalid mixture")
    return u/u.sum()


def certificate(d,q,p):
    if q.shape!=(d.shape[1],) or p.shape!=(d.shape[0],):
        raise ValueError("certificate width")
    for w in (q,p):
        if np.min(w)<0. or not abs(w.sum()-1.)<1.e-12:
            raise ValueError("not a distribution")
    lo=float((d*q).sum(1).min())
    hi=float((d*p[:,None]).sum(0).max())
    if not -1.e-10<=hi-lo<=TOL:
        raise ArithmeticError(("uncertified gap",lo,hi))
    return min(lo,hi),max(lo,hi)


def solve(d,bland=False):
    d=np.asarray(d,dtype=np.float64)
    if d.ndim!=2 or not d.size or not np.isfinite(d).all():
        raise ValueError("invalid payoffs")
    n,m=d.shape
    # Shift the game strictly positive. Maximize sum(t), t >= 0,
    # (D/scale + 2)^T t <= 1. At optimum t/sum(t) is a rival mixture.
    # The prices of the m slack columns give the unnormalised read mixture.
    scale=max(float(np.abs(d).max()),1.e-12)
    t=np.zeros((m+1,n+m+1),np.float64)
    t[:m,:n]=2.+d.T/scale
    t[:m,n:n+m]=np.eye(m)
    t[:m,-1]=1.
    t[m,:n]=-1.
    basic=np.arange(n,n+m)
    for step in range(1001):
        cost=t[m,:-1]
        neg=np.flatnonzero(cost< -1.e-12)
        if len(neg)==0:
            out=np.zeros(m+n)
            out[basic]=t[:m,-1]
            p=weights(out[:n])
            q=weights(cost[n:])
            try:
                low,high=certificate(d,q,p)
            except (ArithmeticError,ValueError):
                if not bland:
                    return solve(d,True)
                raise
            return q,p,low,high,step
        col=neg[0] if bland else cost.argmin()
        v=t[:m,col]
        high=np.flatnonzero(v>1.e-12)
        if not len(high):
            break
        ratios=t[high,-1]/v[high]
        candidates=high[ratios<=ratios.min()+1.e-13]
        row=candidates[basic[candidates].argmin()]
        pivot=t[row]/t[row,col]
        t-=t[:,col,None]*pivot[None,:]
        t[row]=pivot
        basic[row]=col
    if not bland:
        return solve(d,True)
    raise ArithmeticError("no certified solution")


def bounds(banks,targets):
    n=len(banks)
    q=np.zeros((n,KEYS),np.float64)
    p=np.zeros((n,N*(A-1)),np.float64)
    summary=np.zeros((n,3),np.float64)
    for i,(b,y) in enumerate(zip(banks,targets,strict=True)):
        d=margin_matrix(b,y)
        r,s,lo,hi,steps=solve(d)
        q[i]=r
        p[i,:len(s)]=s
        summary[i]=(lo,hi,steps)
    return q,p,summary


def validate(banks,targets,q,p,summary):
    for b,y,x,m,values in zip(banks,targets,q,p,summary,strict=True):
        d=margin_matrix(b,y)
        assert not m[len(d):].any()
        lo,hi=certificate(d,x,m[:len(d)])
        np.testing.assert_allclose((lo,hi),values[:2],atol=2.e-12,rtol=0.)
    return True


def exact(raw,truth):
    # Include first stop and ignore the tail after it.
    assert (truth==26).any(-1).all()
    need=(truth==26).cumsum(-1)-(truth==26).astype(int)==0
    return ((raw==truth)|~need).all(-1)

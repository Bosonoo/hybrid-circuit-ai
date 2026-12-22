"""SAFEKEEP. A finite owner-contact bank. All updates use observed characters only."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_cell as fly
from flyleaf_cell import rc
from resonancer_cell import choice,total,paired

ROWS=32
THRESHOLD=.875
SOURCES=("hard","rotated","unrelated","exchange","prior","reversed")
ARMS=("never","always","original","match",*SOURCES)


def blank():
    return np.zeros((ROWS,rc.WIDTH),dtype=np.float64)


def advance(rails,bank,turn):
    """Complete one owner turn, shifting exactly once for each nonempty word."""
    b=bank.copy()
    assert b.shape==(ROWS,rc.WIDTH)
    z=np.ones(rc.WIDTH)
    active=False
    n=0
    for c in turn+" ":
        k=rc.letter(c)
        if k>=0:
            z=rc.propagate(rails,z,k)
            active=True
        elif active:
            b[:-1]=b[1:].copy()
            b[-1]=z
            z=np.ones(rc.WIDTH)
            active=False
            n+=1
    return b,n


def path(rails,turns):
    b=blank()
    count=0
    for turn in turns:
        b,n=advance(rails,b,turn)
        count+=n
    return b,count


def best(b,z):
    # All nonempty stored and proposed words have norm sqrt(WIDTH).
    # Empty rows do not register as evidence.
    assert b.shape==(ROWS,rc.WIDTH) and z.shape==(rc.WIDTH,)
    v=(b@z)/rc.WIDTH
    return float(max(0.,v.max()))


def compare(rails,turns,other,exchange,z):
    p,n=path(rails,turns[:-1])
    b,m=advance(rails,p,turns[-1])
    q=best(b,z)
    flip=best(b[::-1],z)
    assert q==flip
    return dict(hard=q,rotated=best(b,np.roll(z,rc.TURN)),
        unrelated=best(path(rails,other)[0],z),exchange=best(path(rails,exchange)[0],z),
        prior=best(p,z),reversed=flip,words=n+m,discarded=max(0,n+m-ROWS),last=m)


def branches(w,match,original,values):
    u=float(w[0]*match+w[1])
    take=int(u>0.)
    actions={k:take*int(values[k]<THRESHOLD) for k in SOURCES}
    return dict(never=0,always=1,original=int(original>0.),match=take,**actions)


def summary(q,cases):
    both={}
    for s,r in zip(q,cases,strict=True):
        e=s["event"]
        if e in ("hypothesis","change","suggest","commit"):
            key=(s["panel"],s["j"],s["draw"])
            offset=int(e in ("change","commit"))
            row=both.setdefault(key,[None,None])
            assert row[offset] is None
            row[offset]=r
    assert len(both)==48 and all(a and b for a,b in both.values())
    result=paired(list(both.values()))
    del result["passed"]  # The retained comparison from RESONANCER has an older criterion.
    result["needed"]=min(2,result["bound"]-result["before"])
    result["clean"]=int(not any(result[k] for k in ("losses","stale","imagined")))
    result["threshold"]=int(result["clean"] and result["repairs"]>=result["needed"])
    return result

"""Stroke timing, optical calibration geometry and the reserved motor order."""
from functools import lru_cache
from hashlib import sha256
import json
import random
import numpy as np
from frieze_art import sketches

STEPS=448
PITCH=244.
STUDY=2475601
SHAPES=sketches()
TRIPS=((0,2,4),(1,3,5),(2,1,4),(5,0,3))


def anchor(slot):
    return np.array([slot//2+(-56. if slot%2==0 else 50.)/PITCH,
                     (35. if slot%2==0 else -8.)/PITCH])


def model(k):
    return tuple(np.array(p,dtype=float) for p in SHAPES[k])


def lengths(path):
    return np.hypot(*np.diff(path,axis=0).T)


@lru_cache(None)
def teaching(k):
    body=model(k)
    a=np.array([0.,0.])
    sections=[]
    for m in body:
        sections.extend(((np.stack([a,m[0]]),0),(m,1)))
        a=m[-1]
    sections.append((np.stack([a,np.zeros(2)]),0))
    distance=np.array([lengths(p).sum() for p,_ in sections])
    base=np.array([2+3*v for p,v in sections],int)
    moving=(STEPS-base.sum()-8)*distance/distance.sum()
    count=np.floor(moving).astype(int)
    left=STEPS-int(base.sum()+count.sum())-8
    count[np.argsort(count-moving,kind="stable")[:left]]+=1
    z=np.zeros((1,2))
    xy=[z]*4
    ps=[0.]*4
    for j,(p,on) in enumerate(sections):
        s=np.cumsum(np.r_[0.,lengths(p)])
        times=np.linspace(0,s[-1],count[j]+1)[1:]
        x=np.array([np.interp(times,s,p[:,i]) for i in range(2)]).T
        xy.extend([p[:1]]*(1+2*on)+[x]+[p[-1:]]*(1+on))
        ps.extend([float(on)]*(base[j]+count[j]))
    seq=np.concatenate(xy+[z]*5,axis=0)
    result=np.column_stack((seq[:-1],np.diff(seq,axis=0),ps+[0.]*4))
    assert result.shape==(STEPS,5) and np.isfinite(result).all()
    return result


def paper(j):
    r=random.Random(STUDY+2017*j)
    p=r.choice((224,228,232,236,240,248,252,256))
    return dict(center=400-p+r.randint(-6,6),row=r.randint(195,254),pitch=p,
                x=r.randint(16,782),y=r.randint(18,429))


def commands(traveller,cities):
    return tuple(i for p in cities for i in (traveller,p+6))


def exams():
    for j in range(48):
        a=j//8
        v=TRIPS[j//2%4]
        route=tuple((k+a)%6 for k in v[::1-2*(j%2)])
        yield dict(index=j,traveller=a,order=route,contacts=commands(a,route),layout=paper(j//2))


def freeze():
    rows=list(exams())
    assert len({r["contacts"] for r in rows})==48
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a["order"]==b["order"][::-1] and a["layout"]==b["layout"]
        assert len(set(a["order"]))==3
    h=sha256(json.dumps(rows,sort_keys=True).encode())
    for slot in range(6):
        h.update(anchor(slot).astype("<f8").tobytes())
    for i in range(len(SHAPES)):
        for stroke in model(i):
            h.update(stroke.astype("<f8").tobytes())
        h.update(teaching(i).astype("<f8").tobytes())
    return h.hexdigest()

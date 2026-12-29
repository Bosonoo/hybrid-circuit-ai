"""Observational contrasts. No fitting, labels, model or dependencies."""
from math import fsum,sqrt,isfinite
from itertools import product

SITES=("layer3","layer7","layer12","basis","unrelated")
SCORES=("raw","mixed")
PAIR=tuple(product(range(2),repeat=2))
EPS=1.e-12
SCALE=10**9


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b,strict=True))


def avg(x,sign):
    assert set(x)==set(PAIR)
    u=[x[j]for j in PAIR]
    assert len(u[0])
    return tuple(fsum((-1 if sign(*key)else 1)*v for key,v in zip(PAIR,line))/4
                 for line in zip(*u,strict=True))


def contrast(x):
    """Return Walsh contrasts over transfer (r) and person asked (w)."""
    assert set(x)==set(PAIR) and all(isfinite(y)for t in x.values()for y in t)
    return (avg(x,lambda r,w:r),avg(x,lambda r,w:w),avg(x,lambda r,w:r^w))


def signal(x,y):
    result={}
    directions=[]
    for v,group in enumerate((x,y)):
        facts=contrast(group)
        norms=[dot(a,a)for a in facts]
        strength=fsum(norms)
        item=dict(transfer=sqrt(norms[0]),asked=sqrt(norms[1]),joint=sqrt(norms[2]),
                  share=norms[2]/strength if strength>EPS**2 else 0.)
        for k,z in item.items():result[f"{k}{v}"]=round(SCALE*z)
        directions.append(facts[2])
    x,y=directions
    xx,yy=dot(x,x),dot(y,y)
    available=int(min(xx,yy)>EPS**2)
    cos=round(SCALE*dot(x,y)/sqrt(xx*yy)) if available else 0
    assert abs(cos)<=SCALE
    return dict(**result,cosine=cos,available=available)


def pressure(a,b,top,chosen,other):
    assert all(isfinite(x)for x in (a,b,top))and top>=max(a,b)
    assert not (chosen and other)
    assert (not chosen or a==top)and (not other or b==top)
    lead=round((a-b)*SCALE)
    assert (lead>0)-(lead<0)==(a>b)-(a<b)
    return dict(lead=lead,preferred=int(a>b),tie=int(a==b),won=int(chosen),opposite=int(other),
                third=int(top>max(a,b)),loss=round(SCALE*(top-a)))

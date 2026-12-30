"""GRIDWIRE continuous decoder for one or multiple binary measurements.

Opening symbols 0,...,B-1 repeat. If singleton is true the last symbol B
occurs once. A word at a site with symbol a and mark bits w is a + q*w.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from markwire import clipped


def channels(q,m):
    a,b=0,q
    while b>a+1:
        z=(a+b)//2
        if z**m>=q:b=z
        else:a=z
    assert 1<=a and a**m<q<=(a+1)**m
    return a


def bits(v,m):
    return tuple((v>>j)&1 for j in range(m))


def feasible(z,idle,p):
    return all((p-2*c if b else 2*c-p)>=0 for c,b in zip(z,idle,strict=True))


def match(choices):
    """Alternating paths. Deterministic given the public grid, no dataset."""
    use={}
    def extend(i,seen):
        for p in choices[i]:
            if p in seen:continue
            seen.add(p)
            if p not in use or extend(use[p],seen):
                use[p]=i
                return True
        return False
    for i in range(len(choices)):
        assert extend(i,set()),"no injection"
    result={i:p for p,i in use.items()}
    assert len(result)==len(choices)
    return tuple(result[i] for i in range(len(choices)))


@dataclass(frozen=True)
class Book:
    j:int
    idle:tuple
    digit:tuple
    method:str
    short:bool
    special:int


@dataclass(frozen=True)
class Plan:
    T:int
    m:int
    B:int
    singleton:int
    idle:int
    p:int
    books:tuple

    @property
    def q(self):
        return self.B+self.singleton

    @property
    def radius(self):
        return F(1,self.p*(2-self.idle))


@lru_cache(maxsize=32)
def plan(T,m,B=1,singleton=1,idle=1):
    assert min(T,m,B)>=1 and idle in (0,1) and singleton in (0,1)
    q=B+singleton
    assert q>=2
    if idle and q>2:assert T>=m+1+singleton
    p=channels((B<<(T-1))+singleton,m)
    steps=[]
    zero=(0,)*m
    for j in range(1,T+1):
        special=singleton and j==T
        keys=tuple(range(q<<(j-1)))
        sole=B if special else -1
        def canonical(v):
            return sole if special and v%q==B else v
        distinct=sorted({canonical(v) for v in keys})
        def last(v):
            return bits((v//q)|((v==sole)<<(j-1)),m)
        def regular(v):
            return bits(v//q,m)
        if idle and q==2 and (j<=m):
            # Covers the edge k=m-1. In this case corners are sufficient.
            method="compressed" if special else "literal"
            flags=last if special else lambda v:bits(v,m)
            d={v:tuple(p*(1-b) for b in flags(v)) for v in distinct}
        else:
            method="silent" if not idle else "marks"
            flags=regular if idle else lambda v:zero
            grid=list(product(range(p+1),repeat=m))
            def eligible(v):
                code=flags(v)
                parity=v%q==B
                check=singleton and not special
                return [z for z in grid if (not idle or feasible(z,code,p))
                        and (not check or sum(z)%2==parity)]
            # The specialized point at the last event has no prior marks here.
            choices=[eligible(v) for v in distinct]
            d=dict(zip(distinct,match(choices),strict=True))
        assert len(set(d.values()))==len(distinct)
        book=Book(j,tuple(flags(canonical(v)) for v in keys),
                  tuple(d[canonical(v)] for v in keys),method,bool(special),sole)
        steps.append(book)
    return Plan(T,m,B,singleton,idle,p,tuple(steps))


def send(cfg,j,w):
    """All actual emission rules use private bits. Never read a future flag."""
    b=cfg.books[j-1]
    h=cfg.q<<(j-1)
    i=w%h
    out=b.idle[i]
    if (w//h)%2:
        out=tuple((u-1+F(2*z,cfg.p)) if cfg.idle else F(z,cfg.p)
                  for u,z in zip(out,b.digit[i],strict=True))
    assert all(0<=v<=1 for v in out)
    return out


def transmission(cfg,words,fault,alpha):
    """Experiment only. The decoder sees y,x,alpha. No fault signs or IDs."""
    assert 0<=alpha<1
    n=len(words)
    x=F(1,n)
    y=[]
    for j in range(1,cfg.T+1):
        signals=list(zip(*(send(cfg,j,w) for w in words),strict=True))
        errors=tuple(fault(j,g)*cfg.radius*alpha for g in range(cfg.m))
        assert max(map(abs,errors))<=alpha*cfg.radius
        y.append(tuple((sum(s)+e)*x for s,e in zip(signals,errors,strict=True)))
    return x,y


def holes(cfg,b,x,original,hits):
    """Compute the required sum of idle bits scaled by x."""
    t=b.j-1
    if b.method=="silent":
        return (0,)*cfg.m
    if b.method=="literal":
        return tuple([x*original]+[2*x]*t+[0]*(cfg.m-1-t))
    if b.short:
        return tuple([2*x-h for h in hits[:cfg.m]]
                     +([x]+[0]*(cfg.m-1-t) if t<cfg.m else []))
    return (2*x,)*min(t,cfg.m)+(0,)*max(0,cfg.m-t)


def combine(cfg,observed,x,original,alpha):
    """Original is the known fixed number of nonbackground opening symbols."""
    assert 0<=alpha<1
    r=F(alpha)/2
    totals=[]
    hits=[]
    for b,y in zip(cfg.books,observed):
        offset=holes(cfg,b,x,original,hits)
        target=[cfg.p*((v-o+2*x)/2 if cfg.idle else v)
                for v,o in zip(y,offset,strict=True)]
        sums=[tuple(clipped((x/2-abs(u-x*d))/(F(1,2)-r),x)
                    for d in range(2*cfg.p+1)) for u in target]
        if cfg.singleton and not b.short:
            if b.method=="literal":
                # Digit p means idle=0, zero means the opening one.
                hits.append(sums[0][cfg.p])
            else:
                flag=0
                for v in sums:
                    odd=sum(v[1::2])
                    flag=abs(flag-odd)
                hits.append(flag)
        totals.append(tuple(sum(k*a for k,a in enumerate(v)) for v in sums))
    return totals,hits


def receiver(cfg,prior,x,path):
    """One terminal answer per site. prior includes the current private marks."""
    totals,hits=path
    depth=len(totals)
    q=cfg.q
    state=[x*int(i==prior%(q<<depth)) for i in range(q<<depth)]
    for j in range(depth,0,-1):
        book=cfg.books[j-1]
        half=q<<(j-1)
        carry=state[:half]
        mark=state[half:]
        active=sum(mark)
        partner=[v-sum(d[i]*a for i,a in enumerate(mark))
                 for v,d in zip(totals[j-1],zip(*book.digit,strict=True),strict=True)]
        for h,label in enumerate(book.digit):
            candidate=min(clipped(x-abs(y-c*x),x) for c,y in zip(label,partner,strict=True))
            if book.short and h%q==cfg.B:
                # A single label covers the opener's possible histories.
                for bit,seen in zip(bits(h//q,j-1),hits,strict=True):
                    candidate=min(candidate,seen if bit else x-seen)
            carry[h]+=min(active,candidate)
        state=carry
    return tuple(state)

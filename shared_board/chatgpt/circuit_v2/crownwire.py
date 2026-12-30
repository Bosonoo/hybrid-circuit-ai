"""CROWNWIRE. Six levels using a public omission at the activation date.

Exact rational channel. Scaled predicates are checked on their positive
support. No sign is transmitted back after the read.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ridgewire import inject
from markwire import code,prior
from crestwire import bit

TAGS=(0,2,3)


def unused(s):
    observed={k for i,a in enumerate(TAGS)for j,b in enumerate(TAGS)
              if a+b==s for k in (i,j)}
    assert len(observed)in (1,2)
    return min(set(range(3))-observed)+3


@lru_cache(maxsize=2)
def letters(k,m):
    r=k-m
    assert m<=r<2*m and (1<<r)<3**m
    center=(1,)*m
    groups={y:tuple(z for z in product(*[(bit(y,i)*2,1)for i in range(m)])
                    if z!=center) for y in range(1<<m)}
    key=inject([groups[y%(1<<m)] for y in range(1<<r)])+(center,)
    return key,{v:i for i,v in enumerate(key)}


def place(a,skip,t):
    assert a!=skip
    return a+t*(a if a<skip else a-5)


def protected(w,r,e):
    # Delete the opening contact only if it was in the first r events.
    # If still present at r, S is now an ordinary color with literal flags.
    v=code(w%(2<<r),r+1)
    return v,(w>>(1+r))%(1<<(e-r))


class Reader:
    def __init__(self,k,m,x,K):
        self.k,self.m,self.r=k,m,k-m
        self.book,self.inverse=letters(k,m)
        self.x,self.t=x,min(x*K,F(1,2))/6
        self.skips=[]
        self.reports=[]
        self.spent=None
        self.first=[]

    def send(self,w,idle):
        r,e=self.r,len(self.reports)
        flag=bit(w,e+1)
        if e<r:
            return tuple(self.base(w%(2<<e),flag,idle,h) for h in range(self.m))
        i=e-r
        v,b=protected(w,r,e)
        out=[]
        for h,y in enumerate(self.book[v]):
            if h>=i:
                normal=1-bit(v,h)
                z=F(TAGS[y],4)
            else:
                normal=1-bit(b,h)
                z=place(y+3*bit(b,h),self.skips[h],self.t)/5
            active=normal+2*z-1 if idle else z
            assert 0<=active<=1
            out.append(active if flag else normal*idle)
        return tuple(out)

    @staticmethod
    def base(w,flag,idle,h):
        z=F((w>>(2*h))&3,3)
        return z if flag else idle*(1-z)

    def receive(self,y,idle):
        r,e,m,x=self.r,len(self.reports),self.m,self.x
        records=[]
        for h,obs in enumerate(y):
            if e<r:
                total=sum((1 if j==0 else 2)*(1<<(j%2))
                          for j in (2*h,2*h+1)if j<=e)
                D=3
                z=(D*(obs-1+2*x)+total*x)/2 if idle else D*obs
            else:
                if h<e-r:
                    z=5*(obs-1+4*x)/2 if idle else 5*obs
                    records.append(z)
                    continue
                D=4
                count=2-(h==self.spent)
                z=D*(obs-1+(count+2)*x)/2 if idle else D*obs
            q=(z+x/2)//x
            assert 0<=q<=2*D and abs(z-q*x)<=D*x*(1+self.t/2)/10<x/2
            records.append(q)
        self.reports.append(records)
        if e<r:
            # This is the sum of the two literal words, not a carry-free OR.
            z=sum(row<<(2*h)for h,row in enumerate(records))
            hit=z%2
            adjusted=z//2
            if hit and self.spent is None:
                self.spent=e
                adjusted+=1<<e
            elif hit:adjusted-=1<<self.spent
            self.first.append(adjusted)
        elif e<self.k:
            self.skips.append(unused(records[e-r]))

    def read(self,v,w,i):
        records=self.reports[self.r+i]
        t,x=self.t,self.x
        tags=[]
        mask=0
        for h,q in enumerate(self.book[v]):
            if h>=i:
                tags.append(TAGS.index(records[h]-TAGS[q]))
                continue
            skip=self.skips[h]
            c=place(q+3*bit(w,h),skip,t)
            y=records[h]-x*c
            margins={a:x*(1+t)/2-abs(y-x*place(a,skip,t))for a in range(6) if a!=skip}
            y1=[s for s,val in margins.items()if val>0]
            assert len(y1)==1
            win=y1[0]
            self.low=min(self.low,margins[win])
            mask+=(win//3)<<h
            tags.append(win%3)
        return self.inverse[tuple(tags)],mask

    def output(self,w):
        self.low=self.x
        r,e=self.r,len(self.reports)
        if e>=r:
            v,z=protected(w,r,e)
            for i in range(e-r-1,-1,-1):
                flag,z=divmod(z,1<<i)
                if flag:v,z=self.read(v,z,i)
        else:v=code(w%(2<<e),e+1)
        for j in range(min(e,r)-1,-1,-1):
            flag,v=prior(v,j+1)
            if flag:v=self.first[j]-v
            assert 0<=v<=1<<j
        assert v in (0,1)
        return (2*v-1)*self.low


def simulate(words,k,m,idle,fault,extra=0,K=1,regime="closed",trace=None):
    assert min(words)>=0 and sum(w&1 for w in words)==1 and extra>=0
    assert max(words)<1<<(k+2) and idle in (0,1) and K>=1
    x=F(1,len(words)+extra)
    reader=Reader(k,m,x,K)
    t=reader.t
    s=dict(clean=F(1),half=F(1,2),small=F(1,10**27),closed=F(0),beyond=-t/2)[regime]
    radius=x*(1+idle)*(1-s)/10
    floor=x*(s+t)/2
    sites=list(words)+[0]*bool(extra)
    for e in range(k+1):
        assert sum(bit(w,e+1)for w in words)==2
        y=[0]*m
        for j,w in enumerate(sites):
            display=reader.send(w,idle)
            for h,v in enumerate(display):
                assert 0<=v<=1
                y[h]+=(extra if j==len(words)else 1)*v
        noise=[fault(e,h)for h in range(m)]
        assert all(isinstance(v,(int,F))and abs(v)<=1 for v in noise)
        reader.receive([x*a+radius*b for a,b in zip(y,noise,strict=True)],idle)
        out=tuple(reader.output(w)for w in sites)
        assert all(abs(y)>=floor for y in out)
        if trace:trace(reader,sites,floor)
        yield out

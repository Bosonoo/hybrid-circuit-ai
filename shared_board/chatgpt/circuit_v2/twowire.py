"""TWOWIRE. A silent scalar on each of two dates. A known color inventory
contains one growing background class. The shared opening scale is exact.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations


def threshold(q,s):
    """Return P and attainment, at supremum 1/(2P)."""
    if q<2 or s<0 or s>=q:raise ValueError("q>=2, 0<=s<q")
    if s==0:return 2*q-1,True
    if q==3 and s==2:return 3,False
    if q==4 and s>=2:return 7-s,s==2
    if q==5 and s>=3:return 7,False
    return 2*q-2,True


def setup(q,s):
    # Original colors q-s,...,q-1 are singletons. A merged color need not
    # transmit whether it participated in the first exchange on date two.
    if s==0:return tuple(range(q)),()
    if q==3 and s==2:return (0,1,2),(1,2)
    if q==4 and s==2:return (0,4,1,2),(2,3)
    if q==4 and s==3:return (0,1,2,4),(1,2,3)
    if q==5 and s>=3:return (0,1,2,4,7),tuple(range(3 if s==3 else 1,5))
    return (*range(q-1),2*q-3),(q-1,)


def edges(q,s):
    return tuple(combinations(range(q),2))+tuple((a,a) for a in range(q-s))


def orientation(q,merged):
    # Place two labels delivering the same color under the crowded first
    # sum side by side. At q=2 with one singleton two such sums are possible.
    ordinary=[a for a in range(q) if a not in merged]
    led=[(ordinary[0],1),(ordinary[-1],0)]
    return tuple(led+[(a,h)for a in range(q)
                     for h in range(1 if a in merged else 2)if (a,h)not in led])


def local(z,a,h,total,first):
    """True local symbol after date one, from a private record and a sum."""
    return a if not h else first.index(total-z)


@dataclass(frozen=True)
class Design:
    q:int
    s:int
    P:int
    closed:bool
    first:tuple
    merged:tuple
    labels:tuple
    totals:tuple
    panels:dict

    def d(self,a,h):
        return self.labels.index((a,0 if a in self.merged else h))

    def signal(self,d,x,total):
        if not self.closed:return F(d)
        _,cut=self.panels[total]
        t=x/(self.P+1)
        return d+(d if d<=cut else d-self.P)*t

    def observed(self,y1,x):
        den=max(self.first)
        assert 0<=den<self.P
        rho=F(den,2*self.P)
        votes=[min(x,max(0,(x/2-abs(den*y1-t*x))/(F(1,2)-rho)))for t in self.totals]
        assert sum(votes)==x
        return self.totals[votes.index(x)]

    def strict_sum(self,y1,x):
        # The strict-radius procedure needs only one nonzero entry.
        den=max(self.first)
        levels=[max(0,x/2-abs(den*y1-t*x)) for t in self.totals]
        assert sum(t>0 for t in levels)==1
        return self.totals[levels.index(max(levels))],max(levels)

    def symbol(self,y1,y2,x,a,h,on):
        if self.closed:
            S=self.observed(y1,x)
            mass=x
        else:
            S,mass=self.strict_sum(y1,x)
        values=self.panels[S][0]
        if not on:
            answer=local(self.first[a],a,h,S,self.first)
            return tuple(mass*(1 if b==answer else -1)for b in range(self.q))
        own=self.signal(self.d(a,h),x,S)
        partner=self.P*y2-own*x
        levels=[F(0)]*self.q
        radius=x*(1+(x/(self.P+1)if self.closed else 0))/2
        for d,b in enumerate(values):
            if b<0:continue
            c=self.signal(d,x,S)
            levels[b]=max(levels[b],min(mass,radius-abs(partner-c*x)))
        assert sum(u>0 for u in levels)==1
        best=max(levels)
        return tuple(2*v-best for v in levels)


@lru_cache(maxsize=128)
def make(q,s):
    P,closed=threshold(q,s)
    first,merged=setup(q,s)
    assert len(set(first))==q and min(first)==0 and max(first)<=P-int(closed)
    assert all(a>=q-s for a in merged)
    labels=orientation(q,merged)
    assert len(labels)==2*q-len(merged)<=P+1
    forms={}
    for a,b in edges(q,s):
        forms.setdefault(first[a]+first[b],[]).append((a,b))
    panels={}
    for total,group in forms.items():
        row=[-1]*len(labels)
        for a,b in group:
            if a in merged or b in merged:assert len(group)==1
            for d,(letter,hit) in enumerate(labels):
                if letter in merged:hit=int(letter in (a,b))
                elif hit and letter not in (a,b):continue
                elif not hit and letter>=q-s and letter in (a,b):continue
                value=local(first[letter],letter,hit,total,first)
                assert row[d]in (-1,value)
                row[d]=value
        cut=None
        if closed:
            assert len(row)==P+1
            cut=next(i for i in range(P) if -1 in row[i:i+2]or row[i]==row[i+1])
        panels[total]=(tuple(row),cut)
    return Design(q,s,P,closed,first,merged,labels,tuple(sorted(forms)),panels)


def simulate(letters,pair1,pair2,design,noise1,noise2,extra=0):
    x=F(1,len(letters)+extra)
    S=design.first
    d=max(S)
    y=x*(sum(F(S[letters[i]],d)for i in pair1)+noise1)
    if design.closed:
        h=design.observed(y,x)
        mass=x
    else:
        h,mass=design.strict_sum(y,x)
    signals=[]
    sites=list(letters)+[0]*bool(extra)
    first=[]
    for i,a in enumerate(sites):
        flag=int(i in pair1)
        b=local(S[a],a,flag,h,S)
        first.append(tuple(mass*(1 if u==b else -1)for u in range(design.q)))
        if i in pair2:signals.append(design.signal(design.d(a,flag),x,h)/design.P)
    assert len(signals)==2 and all(0<=v<=1 for v in signals)
    y2=x*(sum(signals)+noise2)
    last=tuple(design.symbol(y,y2,x,a,int(i in pair1),int(i in pair2))
               for i,a in enumerate(sites))
    return tuple(first),last

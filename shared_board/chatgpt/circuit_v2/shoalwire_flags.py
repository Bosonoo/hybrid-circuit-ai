"""SHOALWIRE. Corrected two-pivot extension of the first-family stopping controls."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from pathlib import Path
from time import monotonic
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import shoalwire as first
from secondwire_opt import cost


def tree(law):
    """Full two-pivot cost. Summands carry their unconditional prefix masses."""
    assert law and len({len(x) for x in law})==1 and sum(law.values())==1
    t=len(next(iter(law)))
    def roll(xs,i,j,pivot):
        if not xs:return F()
        if i==t:
            return F() if j<2 else sum(p*cost(pivot,0,j)for _,p in xs)
        off=[]
        on=[]
        for flags,p in xs:
            (on if flags[i] else off).append((flags,p))
        z=roll(off,i+1,j,pivot)
        if not on:return z
        if j==0:return z+roll(on,i+1,1,0)
        def choose(e):
            chance=roll(on,i+1,j+1,e)
            if e>=j+1:return chance
            commit=sum(p*cost(e,j+1,sum(flags))for flags,p in on)
            return min(chance,commit)
        return z+(min(choose(1),choose(2)) if j==1 else choose(pivot))
    return roll(list(law.items()),0,0,0)


@lru_cache(None)
def parts(chances):
    """Saved cost given that the second execution has just occurred."""
    vals=[(F(1),F(0))]
    for q in chances[::-1]:
        a,b=vals[-1]
        vals.append(((1-q)*a,(1-q)*b+q*a))
    def fee(j,u,v):
        return min((16*j-28)*u,16*(1-u)-12*v)
    x=fee(2,*vals[-1])
    y=4*(1-vals[-1][0])
    prior=[F(1)]
    for t,q in enumerate(chances):
        for i,p in enumerate(prior):
            x+=p*q*fee(i+3,*vals[len(chances)-1-t])
            y+=p*q*fee(i+2,*vals[len(chances)-1-t])
        prior=[(1-q)*a+q*b for a,b in zip([*prior,0],[0,*prior],strict=True)]
    return x,y


def price(chances):
    assert all(isinstance(q,F) and 0<=q<=1 for q in chances)
    best=kept=F()
    none,one=F(1),F(0)
    for j,q in enumerate(chances):
        if one*q:
            p,a=parts(chances[j+1:])
            best+=one*q*min(p,a)
            kept+=one*q*p
        none,one=none*(1-q),one*(1-q)+none*q
    return best,kept


def audit(rev):
    report=[]
    alphabet=list(map(F,['0','1/5','1/2','4/5','1']))
    for t in sorted(range(1,7),reverse=rev):
        count=win=firm=0
        largest=F()
        for p in product(alphabet[::(-1 if rev else 1)],repeat=t):
            v,h=price(p)
            assert h==first.independent(p)[0]
            assert v==tree(first.product_law(p,rev))
            assert 0<=v<=h
            win+=int(v<h)
            firm+=int(v>0)
            largest=max(largest,h-v)
            count+=1
        report.append(dict(t=t,laws=count,costly=firm,changed=win,best=str(largest)))
    return sorted(report,key=lambda x:x['t'])


def correlated():
    law={(1,1,0,0):F(9,11),(1,1,1,1):F(2,11)}
    a,b,z=first.arbitrary(law)
    assert (a,b,tree(law))==(F(36,11),F(32,11),F(8,11))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    opt=parser.parse_args()
    start=monotonic()
    correlated()
    p=audit(opt.reverse)
    table("shoal_two",p,opt.write)
    print(sum(x['laws']for x in p),"laws",sum(x['changed']for x in p),"changed",
          round(monotonic()-start,3))

"""Outward rounding for KEELWIRE component probabilities, including long horizons.

Integer operations only. No simulated trajectories enter the rate table.
"""
from collections import Counter
from math import comb,perm
from fractions import Fraction as F
import argparse
from pathlib import Path
from time import monotonic
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import keelwire as k

UNIT=1<<512
OUT=10**12


def ceil(a,b=1):
    return -((-a)//b)


def rounded(value,up):
    return ceil(value.numerator,value.denominator) if up else value.numerator//value.denominator


def power(x,y,g,u,up):
    assert 0<=x<=y and y>0 and g>=0 and u>0
    div=ceil if up else lambda a,b:a//b
    out=u
    step=div(x*u,y)
    while g:
        if g&1:out=div(out*step,u)
        g>>=1
        if g:step=div(step*step,u)
    return out


def mass(r,v,t,n,u,up):
    assert v<=n and r<=t
    den=n*(n-1)
    a=perm(n,v)*power((n-v)*(n-v-1),den,t-r,u,up)
    return ceil(a,den**r)if up else a//den**r


def formula(t,mode):
    task,p,b=mode
    if task=="shift":return k.inc(t,mode)
    c=k.coefficient(t,mode)
    # A high repeat of the pivot loses both returns. The 1,2 repeat
    # under pivot 2 and a repeated low last (complete) preserve two.
    two=4*int(p==2)
    if b:
        two+=4 if b==t and (task=="whole" or t==2) else 8
    back=4*comb(t-1,2)*int(task=="end")
    three=c+4*(t-1)+32*(t-1)*(t-2)-two-back
    assert two>=0 and three>=0
    h=Counter({(1,2):2,(2,3):8*(t-1),(3,4):back})
    for r,j in ((2,two),(3,three)):
        if not j:continue
        a=min(2,t-r)
        h[r+a,2*r-2+2*a]+=j
    return h


def bounds(t,n,mode,u=UNIT):
    h=formula(t,mode)
    def value(up):
        return F(sum(weight*mass(r,v,t,n,u,up) for (r,v),weight in h.items() if weight),u)
    lo,hi=value(False),value(True)
    assert 0<=lo<=hi
    return lo,hi


def ref(t):
    for mode in k.modes(t):
        formula0=formula(t,mode)
        assert formula0==k.inc(t,mode)
        for n in (2*t,3*t*t,512*t,1024*t*t):
            lo,hi=bounds(t,n,mode)
            exact=k.expected(t,n,formula0)
            assert lo<=exact<=hi
            if n>=512*t:
                a,b=k.interval(t,n,mode)
                assert a<=lo<=hi<=b
        yield mode


def designs(t,g):
    yield "terminal",("end",1,t),-2
    yield "complete",("whole",1,t),-8
    yield "second",("whole",2,t),-8
    yield "drift",("shift",2+(1<<(g//2)),0),-8
    yield "one",("shift",2+(1<<g),0),-12
    yield "three",("shift",2+(3<<g),0),-20


def row(t,n,g,name,mode,limit):
    assert t==1<<(2*g)and n==1<<(3*g)and n>=512*t
    lo,hi=bounds(t,n,mode)
    a,b=k.interval(t,n,mode)
    assert a<=lo<=hi<=b
    def scale(x):return (x-2)*F(n*n,t*t)
    low,high=scale(lo),scale(hi)
    assert (high-low)*OUT<F(1,10**12)
    # Column limit is the limiting value for this sequence, not an estimate.
    # lo12/high12 enclose the explicit warranty. upper12 bounds the optimum.
    return dict(g=g,k=t,n=n,law=name,rank=mode[1],first=2*t*(t-1)//n,
                lo12=rounded(low*OUT,False),high12=rounded(high*OUT,True),
                upper12=rounded(scale(b)*OUT,True),limit=limit)


def main(opts):
    start=monotonic()
    small=sum(1 for t in sorted(range(2,13),reverse=opts.reverse)for _ in ref(t))
    print(small,"formulas",4*small,"rational checks")
    out=[]
    for g in sorted([9,10,11,12,13,14,16,20,24,28,32,40,48,56,64],reverse=opts.reverse):
        t,n=1<<(2*g),1<<(3*g)
        items=list(designs(t,g))
        for name,mode,limit in items[::(-1 if opts.reverse else 1)]:
            out.append(row(t,n,g,name,mode,limit))
    out.sort(key=lambda r:(r["g"],r["law"]))
    table("keel_rates",out,opts.write)
    print(len(out),"bounds",round(monotonic()-start,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())

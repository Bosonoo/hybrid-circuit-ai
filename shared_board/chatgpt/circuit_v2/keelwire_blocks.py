"""KEELWIRE. Local obstructions with an arbitrary exterior threshold.

The exterior score X is a maximum over sites outside the isolated components.
It need not be a singleton. A separate pair of singletons, when included,
represents a specified high date reserved in the block. Strict comparisons
use ranks, never a hidden target supplied to a policy.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import argparse
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import wakewire_proof as w

X=16


def surviving(r,case,blocked=()):
    cols,move=case
    a=[r[z]for z in cols]
    # Below we always require a top inside, either a pivot singleton,
    # a high double, or a middle double from a checked join. Therefore
    # no exterior site can be displaced and win at the same time.
    assert max(a)>r[X]
    good=[]
    for i,j in enumerate(move):
        if i==j or cols[i]in blocked or a[j]<r[X]:continue
        if any(s>=a[j]for h,s in enumerate(a)if h!=i and h!=j):continue
        good.append(cols[i])
    assert len(good)<=2
    return tuple(good)


def projected(r,extra,p):
    joins,repeat,path,star=p
    singles=sorted(w.A+((8,)if extra else ()),key=r.get,reverse=True)
    s,b=singles[:2]
    if s==8 or r[X]>r[s]:return None
    outside=7-s
    if r[outside]>r[s]:return None
    left=[]
    high=[]
    low=[]
    for d in w.A:
        if s==d:continue
        i,j=sorted((s,d))
        v=i+j
        wins=surviving(r,joins[i,j])
        if len(wins)<2:return None
        if d<s:
            assert r[s]>r[v]>max(r[X],r[b])
            assert set(wins)=={s,d}
            assert not surviving(r,repeat[i,j])
            left.append(d)
        elif r[v]>r[s]:
            assert set(wins)=={v,d}
            assert not surviving(r,repeat[i,j])
            high.append(d)
        else:
            assert r[v]<r[d] and b==d and set(wins)=={s,v}
            low.append(d)
    assert len(low)<=1
    if len(left)==2 or len(high)==2:
        assert len(surviving(r,path[s]))<=1
    if s==2:
        if low:
            assert len(surviving(r,path[2]))<=1
        elif b!=4:
            assert len(surviving(r,star))<=1
        else:
            # If both origins win, the opening score on the 1+4
            # double must lose at singleton 2. Returns on a repeated
            # 1,4 pair then lose, as singleton 2 is isolated.
            hops=surviving(r,path[1])
            if len(hops)==2:
                assert 5 in hops
                cols,targets=path[1]
                assert cols[targets[cols.index(5)]]==s
                assert s in repeat[1,4][0]
        if high:
            assert len(surviving(r,path[4],(1,5)))<=1
    if s==1:
        if 4 in high:assert len(surviving(r,path[4],(2,)))<=1
        if 2 in low and extra and r[4]<r[8]:
            assert len(surviving(r,path[2]))<=1
    return (int(extra),s,b,int(bool(low)),int(r[X]>r[b]))


def projections(rev):
    totals=Counter()
    inspected=0
    for extra in ((1,0)if rev else (0,1)):
        devices=w.projections(extra)
        for a in permutations(sorted([*range(1,8+extra),X],reverse=rev)):
            r={v:i for i,v in enumerate(a)}
            inspected+=1
            z=projected(r,extra,devices)
            if z:totals[z]+=1
    assert inspected==403200
    out=[dict(extra=e,s=s,b=b,low=low,above=x,orders=v)
         for (e,s,b,low,x),v in sorted(totals.items())]
    return inspected,out


def factors():
    # Use e=1/512 where increasing in e. Retain a margin for rounding.
    e=F(1,512)
    assert 1-20*e>F(3,4)
    assert 3/(1-20*e)<=4 and 1/(4*(1-20*e))<=F(1,3)
    assert F(1,4)+6*F(1,511)<=F(1,2)
    assert F(1,8)+F(4,512)<=F(1,4)
    assert 4*e+10*e**2<F(1,32)
    # RHS of (4). Penalize 4 m / n separately using m / n <= e.
    assert 48+64+160*e+4*196+1024*e<=1000
    assert 1960+1280+2560*e<=3500
    # Exact conditional probabilities. p1 and p2 are probabilities
    # for two specified sites, with the one-mark case in a fixed order.
    rows=[]
    for t in (2,3,4,5,8,16,32,64,128,256):
        for n in (512*t,512*t+1,1024*t):
            z=F(2,n)
            p0=F((n-2)*(n-3),n*(n-1))
            p1=F(2*(n-2),n*(n-1))
            p2=F(2,n*(n-1))
            assert p0+2*p1+p2==1
            assert p0<=(1-z)**2 and p2<=z*z
            assert p1/(z*(1-z))==F(n,n-1)
            assert F(n,n-1)**t<2 and n*z*z*(1-z)**(t-2)>=F(2,n)
            # Sizes of blocks are small even when t is not.
            for b in range(1,min(5,t)+1):
                for d in range(0,min(2,2*b-2)+1):
                    u=2*(t-b)
                    prob=F(1,(n*(n-1))**b)
                    for j in range(2*b-d):prob*=n-u-j
                    assert prob*n**d>=1-F(4*b*t,n)
                    rows.append(dict(t=t,n=n,r=b,d=d,p=str(prob)))
    return rows


def main(args):
    start=monotonic()
    inspected,out=projections(args.reverse)
    table("keel_blocks",out,args.write)
    tests=factors()
    table("keel_factors",tests,args.write)
    print(inspected,"orders",sum(r["orders"]for r in out),"retained",
          len(tests),"local checks",round(monotonic()-start,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())

"""SHOALWIRE. Fixed local priorities and quantitative contraction examples.

No supplied target or site identifiers enter any scoring transition.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import perm
from pathlib import Path
from time import monotonic
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import shoalwire as g


# States 0/1 before a real date, inactive/untouched opener.
# Then 2/3/4/5/6 stand for ordinary site, untouched opening, spent opening,
# first exchange endpoint, and that endpoint marked again.
ABSENT=(2,3,2,3,4,5,6)
MARKED=(5,4,2,4,4,6,6)
SCORE=(1,4,1,4,0,2,3)


def dense(x,mark,active):
    """Continuous extension on [0,1]^7 with convex input interpolation."""
    def map_(images):
        return [max([x[i]for i,v in enumerate(images)if v==j]+[0])for j in range(7)]
    return tuple((1-active)*v+active*((1-mark)*a+mark*b)
                 for v,a,b in zip(x,map_(ABSENT),map_(MARKED),strict=True))


def nonexpansive():
    vectors=[tuple(int(i==j)for i in range(7))for j in range(7)]
    diff=lambda x,y:max(abs(a-b) for a,b in zip(x,y,strict=True))
    for x in range(7):
        for mark,active in product((0,1),repeat=2):
            dest=(MARKED if mark else ABSENT)[x] if active else x
            assert dense(vectors[x],mark,active)==vectors[dest]
    v=[*vectors,tuple(F(j,7)for j in range(7)),(F(1,3),)*7]
    for a,b in product(v,repeat=2):
        for m,t in product((F(0),F(1,2),F(1)),repeat=2):
            assert diff(dense(a,m,t),dense(b,m,t))<=diff(a,b)
    return len(v)**2*9


def follow(cols,start,k):
    s=[int(j==start)for j in range(len(cols))]
    token=start
    for t in range(1,k+1):
        s=[(MARKED if t in c else ABSENT)[u] for u,c in zip(s,cols,strict=True)]
        a,b=(j for j,c in enumerate(cols)if t in c)
        if token==a or token==b:token=a+b-token
        test=[SCORE[u]for u in s]
        if test[token]<=max([1]+[v for i,v in enumerate(test) if i!=token]):return False
    return True


def full(rev):
    results=[]
    for k in sorted(range(1,6),reverse=rev):
        n=3*k*k
        mass=passed=protected=paths=0
        for cols in g.calendars(k)[::(-1 if rev else 1)]:
            hit=sum(follow(cols,a,k)for a in range(len(cols)))
            paths+=len(cols)
            weight=g.orders(k,cols)*perm(n,len(cols))
            passed+=weight*hit
            mass+=weight
            if g.component(cols) in ((1,2),(2,3)):
                assert hit>=2
                protected+=weight
        assert mass==(n*(n-1))**k
        assert F(protected,mass)>=1-F(24*k*k,(n-1)**2)
        ex=F(passed,mass)
        assert 2-F(48*k*k,(n-1)**2)<=ex<=2+F(2*k*(k-1),n*(n-1))
        results.append(dict(k=k,n=n,starts=paths,protected=str(F(protected,mass)),wins=str(ex)))
    return sorted(results,key=lambda y:y["k"])


def fade(rev):
    """Integer simulation of h'=(h+mark)/2 with diameter one and gap 1/8."""
    n=8
    k=3
    no=possible=all_times=last=total=0
    for p in g.calendars(k)[::(-1 if rev else 1)]:
        cols=(*p,())
        for origin in range(len(cols)):
            e=int(origin==len(p))
            multiplicity=(n-len(p) if e else 1)*g.orders(k,p)*perm(n,len(p))
            h=[int(j==origin)for j in range(len(cols))]
            h.append(0)  # one more unused competitor for any possible origin
            token=origin
            all_ok=True
            for t in range(1,k+1):
                a,b=(j for j,c in enumerate(cols)if t in c)
                if token in (a,b):token=a+b-token
                h[a]+=1<<(t-1)
                h[b]+=1<<(t-1)
                other=max(v for j,v in enumerate(h)if j!=token)
                good=8*(h[token]-other)>(1<<t)
                all_ok&=good
            if not cols[origin]:
                assert not good
                no+=multiplicity
            else:possible+=multiplicity
            total+=multiplicity
            last+=good*multiplicity
            all_times+=all_ok*multiplicity
    assert total==n*(n*(n-1))**k and no+possible==total
    assert F(possible,total)==1-(1-F(2,n))**k
    assert all_times<=last<=possible
    return total,no,all_times,last


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    args=parser.parse_args()
    now=monotonic()
    result=full(args.reverse)
    table("shoal_cell",result,args.write)
    print(nonexpansive(),"comparisons",sum(r["starts"]for r in result),"starts",
          fade(args.reverse),round(monotonic()-now,3))

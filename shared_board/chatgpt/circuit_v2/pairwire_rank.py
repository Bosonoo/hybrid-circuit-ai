"""PAIRWIRE. Two-trade rank bound with content-dependent normalizers.

A check of the five-class relaxation. All numerical comparisons are exact.
Use ordinary Python without external libraries.
"""
import argparse
import itertools as it
import sys
import time
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table, closed, f

BINARY=tuple(it.product((0,1),repeat=5))


def gap(a,b,x,y,h,explicit):
    c=a+x+2*y+h
    d=b+2*x+y+h
    scale=c*d
    # Positive part of the difference of normalized measures. Each holder
    # category has support in one world only. No common denominator supplied.
    total=a*d
    if d>2*c:
        total+=x*(d-2*c)
    if 2*d>c:
        total+=y*(2*d-c)
    if d>c:
        total+=h*(d-c)
    if explicit:
        values=[]
        for l,m,u,v,w in BINARY:
            first=l*a+u*x+2*v*y+w*h
            second=m*b+2*u*x+v*y+w*h
            values.append(d*first-c*second)
        assert max(values)==total==-min(values)
    return total,scale


def multiplicities(n):
    # Worlds have holders A or B and the same trades AC, BF. Partitions
    # use the ORIGINAL bit and every mark revealed so far.
    seen={}
    for j in (1,2):
        counts=[]
        for holder in (0,1):
            tags=[]
            for site in range(n):
                if holder==site:
                    tags.append(holder)
                elif site in (0,2):
                    tags.append(2)
                elif site in (1,3):
                    tags.append(3)
                else:
                    tags.append(4)
            counts.append(tuple(tags.count(k)for k in range(5)))
            # Splitting a class of old histories may enlarge the candidate
            # distributions. It never requires two messages to agree unless
            # both their initial bit and every visible mark agree.
            def signature(s):
                return (int(holder==s),int(s in (0,2)),int(s in (1,3)))[:j+1]
            for k in range(5):
                sig={signature(s)for s in range(n) if tags[s]==k}
                for u in sig:
                    assert seen.setdefault((j,k),u)==u
        assert counts==[(1,0,1,2,n-4),(0,1,2,1,n-4)]


def grid(n,r,reverse):
    choices=range(1,r+1)
    thorough=n<=10 and r<=6
    best,pairs,ties,m=0,1,0,0
    for a,b,x,y,z in it.product(choices[::-1] if reverse else choices, repeat=5):
        u,v=gap(a,b,x,y,(n-4)*z,thorough)
        m+=1
        order=u*pairs-best*v
        if order>0:
            best,pairs,ties=u,v,1
        elif order==0:
            ties+=1
    assert m==r**5
    loss=Q(best,pairs)
    limited=max(f(n,r,b) for b in choices)
    assert loss>=limited
    kind,u,v,w=closed(n,r)
    assert u>=w*loss and (u-w*loss)**2>=4*v
    return dict(n=n,R=r,type=kind,weights=m,messages=m*32*int(thorough),
                best=loss.numerator,den=loss.denominator,ties=ties,
                above=int(loss>limited),exact=int((u-w*loss)**2==4*v))


def branch(n,r,x,y,z):
    # Check the derivative dichotomy and the sign after clearing denominators.
    # All arguments are integer multiples of the same rational scale.
    assert 0<y<=x<=r and z>0
    h=(n-4)*z
    c,d=r+x+2*y+h,r+2*x+y+h
    assert 2*d<3*c
    assert (r+2*x)*c*c>x*d*d
    slope_y=2*x*d*d-(r+2*x)*c*c
    slope_x=2*(y+h)*c*c-(r+2*y+h)*d*d
    if slope_y>=0:
        assert 2*d*d>=3*c*c and x>y and h<3*r and slope_x<0
    # Direct TV of the corresponding two weighted multisets.
    num,den=gap(r,r,x,y,h,False)
    assert num==(r+2*x)*c-x*d and den==c*d
    return int(slope_y>=0)


def run(reverse,write):
    examples=list(it.product(range(4,33),range(1,13)))
    record=[]
    corners=Counter()
    for n,r in (examples[::-1] if reverse else examples):
        multiplicities(n)
        record.append(grid(n,r,reverse))
    for n,r in it.product((4,5,6,7,9,13,29,80,2026),range(1,38)):
        for x in range(1,r+1):
            for y in range(1,x+1):
                for z in sorted({1,y,x,r}):
                    corners[branch(n,r,x,y,z)]+=1
    print("slope_y negative or nonnegative",dict(corners))
    if reverse:
        record.reverse()
    table("adaptive_rank",record,write)
    for k in ("weights","messages","above","exact"):
        print(k,sum(r[k] for r in record))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--reverse",action="store_true")
    a=opts.parse_args()
    start=time.monotonic()
    run(a.reverse,a.write)
    print(round(time.monotonic()-start,4))

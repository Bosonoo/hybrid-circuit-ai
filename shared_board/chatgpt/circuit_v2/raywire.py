"""RAYWIRE. Exact threshold degree on two-type finite families without an anchor.

No numerical approximation or model fitting. A finite-difference certificate
annihilates every homogeneous polynomial below the number of alternations.
An explicit product realizes all required signs.
"""
import argparse
from fractions import Fraction as F
from itertools import product
from math import comb,prod
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table


def witnesses(labels):
    assert labels and all(z in (-1,1) for z in labels)
    prev=None
    idx=[]
    mid=[]
    for i,w in enumerate(labels):
        if w!=prev:
            if i:
                mid.append(2*i-1)
            idx.append(i)
        prev=w
    assert len(idx)==len(mid)+1
    # Equal-spaced sample indices. Keep one from each constant-sign block.
    # The barycentric weights alternate and kill all degrees below d.
    weights=[F(1,prod(abs(j-k) for k in idx if j!=k)) for j in idx]
    d=len(mid)
    assert all(sum(w*labels[j]*j**k for w,j in zip(weights,idx,strict=True))==0
               for k in range(d))
    for j,v in enumerate(labels):
        a=labels[0]*prod(z-2*j for z in mid)
        assert v*a>0
    return idx,mid


def row(d,reverse):
    assert d>=1
    side=range(d,-1,-1) if reverse else range(d+1)
    gap=None
    for j in side:
        factor=1 if j%2 else 2
        u=factor*j
        v=factor*(d-j)
        n=u+v
        label=(-1)**j
        assert (2*n-3*d)*label==d
        # Evaluate the homogeneous separator directly.
        margin=label*prod((2*k-1)*n-2*d*u for k in range(1,d+1))
        assert margin>0
        gap=min(gap,margin) if gap is not None else margin
        for size in (2*d,2*d+1,10**8+d):
            x,y=F(u,size),F(v,size)
            assert label*(2*(x+y)-3*d*F(1,size))==F(d,size)
            assert label*prod((2*k-1)*(x+y)-2*d*x for k in range(1,d+1))==F(margin,size**d)
    for k in range(d):
        for a in range(k+1):
            # Degree k on (u,v)/(u+v). Common denominator d^k.
            assert sum((-1)**j*comb(d,j)*j**a*(d-j)**(k-a) for j in side)==0
    return dict(d=d,worlds=d+1,min_total=d,max_total=2*d,
                raw=1,marked=1,normalized=d,moments=comb(d+1,2),
                coefficient=gap)


def main(reverse,write):
    rows=[row(d,reverse) for d in range(1,33)[::-1 if reverse else 1]]
    table("smooth_degree",sorted(rows,key=lambda v:v["d"]),write)
    data=[]
    for length in range(1,13)[::-1 if reverse else 1]:
        counts=[0]*length
        for signs in product((1,-1) if reverse else (-1,1),repeat=length):
            idx,cut=witnesses(signs)
            counts[len(cut)]+=1
        for d,q in enumerate(counts):
            assert q==2*comb(length-1,d)
            data.append(dict(sites=length,degree=d,patterns=q))
    table("smooth_patterns",sorted(data,key=lambda v:(v["sites"],v["degree"])),write)
    print(len(rows),sum(v["worlds"] for v in rows),sum(v["moments"] for v in rows),
          sum(v["patterns"] for v in data))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    a=p.parse_args()
    main(a.reverse,a.write)

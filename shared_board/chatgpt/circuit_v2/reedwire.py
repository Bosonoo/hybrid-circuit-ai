"""REEDWIRE. One normalized scalar per exchange, exact ReLU decoding.

All values are rational. The main run uses no lookup of the correct holder
inside the update. The unrestricted, many-mean implementation and a direct
token simulation are independent checks.
"""
import argparse
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoothwire as sw


def relu(x):
    return max(x,0)


def bounded(x,cap):
    return relu(x)-relu(x-cap)


def select(b,v):
    # b in {0,1}, abs(v)<=1. Linear combinations and rectifiers only.
    return relu(v+b-1)-relu(-v+b-1)


def transmitter(old,bit):
    # Each history coordinate is a signed bit and flips at each intervening mark.
    # Return the sum in [0,2/7], then update for future use.
    send=sum(F(select(bit,u)+bit,8**(j+1)) for j,u in enumerate(old))
    return send,tuple(u-2*select(bit,u) for u in old)+(bit,)


def digits(m,x,t):
    # The true value at step j is (a_j + tail) x with tail <=4/7.
    # Read the scaled integer by a sum of four saturating ramps.
    for _ in range(t):
        m=8*m
        y=sum(bounded(3*(m-k*x)+x,x) for k in range(1,5))
        yield y-2*x
        m-=y


def decode(m,x,log):
    coeff=list(digits(m,x,len(log)+1))
    # Clip signed scaled coefficients to [-2*x*c_j,2*x*c_j].
    # No unscaled public c_j is used.
    return coeff[0]+sum(bounded(a+2*b,4*b)-2*b
                          for a,b in zip(coeff[1:],log,strict=True))


def frames(words,k):
    for t in range(k+1):
        yield tuple((v>>t)&1 for v in words)


def play(events):
    init=next(events)
    x=F(sum(init),len(init))
    rx=tuple(select(d,x) for d in init)
    signed=tuple((v,) for v in init)
    log=()
    yield rx
    for flags in events:
        # The only shared quantity read from current local sends.
        sent,signed=zip(*(transmitter(old,u) for old,u in zip(signed,flags,strict=True)),
                        strict=True)
        m=sum(sent)/len(sent)
        assert 0<=m<=4*x/7
        c=decode(m,x,log)
        log=log+(c,)
        rx=tuple(y+select(u,c-2*y) for y,u in zip(rx,flags,strict=True))
        yield rx


def verify(w,k):
    n=len(w)
    target=sw.holder(w,0)
    for j,q in enumerate(play(frames(w,k))):
        if j:
            a,b=sw.marks(w,j)
            if target==a:
                target=b
            elif target==b:
                target=a
        assert set(q)=={0,F(1,n)} and sum(q)==F(1,n) and q[target]==F(1,n)
    assert tuple(2*y-F(1,n) for y in q)==sw.rectified(w,k)


def shortcut(x,pattern):
    raw=sum(x*v/F(8**(j+1)) for j,v in enumerate(pattern))
    assert tuple(digits(raw,x,len(pattern)))==tuple(x*(a-2) for a in pattern)


def sample(t,reverse):
    cnt=0
    if t<=4:
        rows=sw.roster(t)
    else:
        r=t//2
        code="long" if t%2 else "even"
        rows=[sw.local(r,code,bs) for bs in itertools.product((0,1),repeat=r)]
    for w in (reversed(rows) if reverse else rows):
        for z in ((7,1,0) if reverse else (0,1,7)):
            verify(w+(0,)*z,t)
            cnt+=1
    # All legal aggregate digits, regardless of whether that sequence can arise.
    digitchecks=0
    if t<=5:
        seq=range(4,-1,-1) if reverse else range(5)
        for code in itertools.product(seq,repeat=t):
            for n in (2,11,10**16+3):
                shortcut(F(1,n),code)
                digitchecks+=1
    return dict(trades=t,histories=cnt,prefixes=(t+1)*cnt,digits=digitchecks,
                means=1+t,comparison=1+math.comb(t+1,2))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    cfg=parser.parse_args()
    start=time.monotonic()
    records=[sample(t,cfg.reverse) for t in range(1,11)[::-1 if cfg.reverse else 1]]
    sw.table("smooth_reed",sorted(records,key=lambda z:z["trades"]),cfg.write)
    print({v:sum(rec[v] for rec in records) for v in ("histories","prefixes","digits")})
    print(round(time.monotonic()-start,3))

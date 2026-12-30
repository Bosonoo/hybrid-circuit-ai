"""PAIRWIRE. Two batches and the all-gap feedback comparison.

Exact rational digit, adversarial error-cell and cost checks. No fits.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_order import count,schedule
from pairwire_feedback import symbols,digits
from pairwire_length import setup,predecessor

ONE=Q(1)
RX=Q(101,100)


def nletters(beta):
    assert beta>0
    x=1+1/(RX*beta)
    q=(x.numerator//x.denominator).bit_length()
    assert 2**(q-1)<=x<2**q
    return q


def budget(b):
    """Number of ratio bins for a low interval of relative size 1/b."""
    def enough(m):
        return pow(101,m)*b.denominator>=b.numerator*pow(100,m)
    lo,hi=0,1
    while not enough(hi):
        lo,hi=hi,2*hi
    while hi>lo+1:
        j=(hi+lo)//2
        if enough(j):
            hi=j
        else:
            lo=j
    assert enough(hi) and not enough(hi-1)
    return hi+1


def tally(n,r,beta,limit):
    size=nletters(beta)
    s=digits(n,size)
    j=count(s+1)
    assert j>=2 and comb(j,j//2)>=s+1
    slots=budget(100*n/((r-1)*limit))
    k=200*slots
    d=1
    while 4*k**d<n:
        d+=1
    assert 4*k**(d-1)<n<=4*k**d
    return size,s,j,slots,d


def large(logn):
    n=2**logn
    r=Q(2)
    j,g=setup(n,r)
    target=g-r*(r-1)/(2*n*n)
    assert target-j>r*(r-1)/n**2
    beta=(target-j)/(g/2)
    q,s,t,b,d=tally(n,r,beta,ONE)
    old=2*digits(n,symbols(n,r))+1
    assert max(d,2)<=min(old,count(n),s+t)
    return dict(log2n=logn,nonadaptive=count(n),sequential=old,q=q,
                first=s,second=t,new=s+t,cells=b,lower=max(2,d))


def regions(n,r,part):
    a=n+2*(r-1)
    b=n+3*(r-1)
    g=r/a
    j=3*r/b-g
    target=j+part*(2*g-j)
    beta=(target-j)/g
    q=nletters(beta)
    assert q>=2
    x=[RX*beta*(2**i-1)for i in range(q+1)]
    assert x[-2]<=1<x[-1]
    assert all(beta+2*a/b*z<v for z,v in zip(x,x[1:]))
    x.pop()
    length=digits(n,q)
    second,masks=schedule(length+1)
    constant=(1<<second)-1
    # Index -1 denotes exclusion. Every excluded marked empty sends
    # throughout batch two. Others send only on their class subsets.
    full=masks+[constant]
    assert all(full[p]&~full[i]for i in range(length+1)
               for p in range(-1,length+1)if i!=p)
    def possible(i,p):
        clean=g*(1-x[i]) if p<0 else r*(3-x[i]-x[p])/b
        # t=(g+e-y)/g ranges over both closed endpoints.
        lo=1-clean/g
        hi=lo+target/g
        left=bisect_right(x,lo)-1
        right=bisect_right(x,hi)-1
        result=tuple(range(left,right+1))
        # Independent intersection with [x[k],x[k+1]).
        assert result==tuple(k for k in range(-1,q)
            if (k<0 or hi>=x[k]) and (k+1==q or lo<x[k+1]))
        for t in result:
            if p<0:
                assert i<=t
            else:
                assert not (i<t and p<t)
        return result
    tags={(i,p):possible(i,p)for i in range(q) for p in range(-1,q)}
    words=[tuple(k//q**j%q for j in range(length))for k in range(n)]
    def classify(addr,cell):
        if any(i>k for i,k in zip(addr,cell)):
            return -1
        return next((j for j,(i,k) in enumerate(zip(addr,cell))if i<k),length)
    totals=[0,0]
    high=low=0
    # Only the unordered marked empties affect the clean signals.
    # A marked holder and all choices of unmarked holder send by status.
    for i in range(n):
        for p in range(-1,i):
            first=words[i]
            other=words[p] if p>=0 else (-1,)*length
            sets=[tags[tag]for tag in zip(first,other)]
            for cell in product(*sets):
                totals[int(p>=0)]+=1
                u=classify(first,cell)
                if p<0:
                    assert u>=0 and full[u]!=constant
                    low+=1
                else:
                    v=classify(other,cell)
                    assert u!=v or u==-1
                    for own,opp in [(u,v),(v,u)]:
                        if own==-1:
                            continue
                        # The unmarked holder sends one on all columns.
                        # At a witness, only that site and the other
                        # marked empty send one, with clean mean 2g.
                        assert (full[opp]&~full[own])!=0
                        high+=1
    assert g>target/2 and 2*g-target/2>g
    return dict(n=n,r=str(r),part=str(part),q=q,first=length,second=second,
                uses=length+second,digits=sum(map(len,tags.values())),
                active=totals[0],passive=totals[1],low=low,high=high)


def slack(n,r,power):
    j,g=setup(n,r)
    c=r-1
    delta=Q(1,10**power)
    eta=delta*r*c/(100*n)
    target=j+delta*r*c/n**2
    assert target<g and j+5*eta/n<target
    assert 7+31+31==69
    # Check exclusion and relative-error constants without decimal floats.
    assert 2*r/100>=eta
    assert 3*r/(Q(97,100)*18*r)<Q(18,100)
    assert 3*r*c/(Q(97,100)*n)<Q(18,100)*(r*(1-18*r/n)-18*r/32)
    assert 1/Q(103,100)-Q(18,100)>Q(79,100)
    assert 1/Q(103,100)>Q(97,100) and 1/Q(97,100)<Q(104,100)
    assert 3*Q(5,8)>Q(103,100)**2
    assert Q(11,10)/Q(97,100)+18*c/(n*Q(97,100)**2)<Q(134,100)
    assert Q(134,100)*r/n<j
    base=Q(104,100)*Q(203,100)-Q(158,100)*Q(99,100)-Q(97,100)*Q(98,100)
    costs=Q(208+158+97,100)
    assert base<=-Q(4,10) and costs<5
    beta=(target-j)/(g/2)
    q,s,t,b,d=tally(n,r,beta,delta)
    next_value=predecessor(n,r,target,r)
    assert r*c/n<=next_value<=4*r*c/n
    for k in range(13):
        v=c*k/12
        assert (r/n)*v-2*delta*r*c/n<=predecessor(n,r,target,v)
        assert predecessor(n,r,target,v)<=(4*r/n)*v-delta*r*c/n
    return dict(n=n,r=str(r),p=power,q=q,first=s,second=t,uses=s+t,
                signatures=200*b,lower=max(2,d))


def run(write,reverse):
    small=list(product((4,6,8,12,16,24,32),(Q(9,8),Q(3,2),Q(2)),
                  (Q(1,64),Q(1,2),Q(7,8),Q(99,100))))
    # Also check the main example with all pairs of marked sites.
    n=256
    r=Q(2)
    j,g=setup(n,r)
    small.append((n,r,1-r*(r-1)/(2*n*n*(g-j))))
    corners=[(n,r,p)for n,r in [(128,Q(17,16)),(200,Q(2)),(256,Q(2)),
             (4096,Q(4)),(10**8,Q(10**6)),(2**64,Q(3,2))]
             for p in (0,1,2,4,8,16,32,64)]
    for key,fn,points in [("rate",large,[(p,)for p in
                (8,10,12,16,24,32,48,64,96,128,256,512,1024,2048)]),
                ("slack",slack,corners),("batch",regions,small)]:
        data=[fn(*z)for z in (reversed(points)if reverse else points)]
        if reverse:
            data.reverse()
        table("precision_"+key,data,write)
        if key=="batch":
            print(data[-1])
            print({k:sum(x[k]for x in data)for k in list(data[0])[-5:]})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    flags=parser.parse_args()
    start=time.monotonic()
    run(flags.write,flags.reverse)
    print(round(time.monotonic()-start,4))

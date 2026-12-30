"""PAIRWIRE. Exact checks of the addressed feedback protocol.

No neural runtime, fit, external libraries or floating-point rounding.
First-column noise is allowed on the open interval (-G/2, G/2), which
contains every closed interval in the achievability claim.
"""
import argparse
from bisect import bisect_left
from fractions import Fraction as Q
import itertools as it
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from pairwire_order import limit, bound, count

RATIOS=(Q(17,16),Q(3,2),Q(2),Q(4),Q(37))
SIZES=(4,5,6,8,10,16,20,32,36,48,64,96,100,127,128,200,256,272,
       512,1024,4096,65536,2**24,2**32)
COSTS=(8,10,12,16,24,32,48,64,96,128,256,512,1024,2048)
ONE=Q(1)
REMAIN=2


def symbols(n,r):
    assert r>1 and n>=4
    c=r-1
    a=c/(n+3*c)
    m=(1+1/(3*a))
    q=(m.numerator//m.denominator).bit_length()
    assert 2**(q-1)<=m<2**q and q>=2
    return q


def digits(n,q):
    d=1
    while q**d<n:
        d+=1
    assert q**(d-1)<n<=q**d
    return d


def bins(n,r):
    """Geometric cells by exact powers, also for n with thousands of bits."""
    z=(r-1)/(1000*r*n)
    def enough(m):
        return pow(101,m)*z.numerator>=pow(100,m)*z.denominator
    a,b=0,1
    while not enough(b):
        b*=2
    while b-a>1:
        h=(a+b)//2
        if enough(h):
            b=h
        else:
            a=h
    assert enough(b) and not enough(b-1)
    return 1+b


def cost(k,r):
    n=1<<k
    q=symbols(n,r)
    b=bins(n,r)
    signatures=16*b**4
    long=count(n)
    short=2*digits(n,q)+1
    low=digits(n//4,signatures)
    c=r-1
    t=limit(n,r)-r*c/(2*n*n)
    valid=n>=100*r
    if valid:
        assert bound(n,r)<t<limit(n,r)
        assert 4*signatures**(low-1)<n<=4*signatures**low
        assert low<=min(long,short)
    return dict(log2n=k,r=str(r),q=q,letters=digits(n,q),old=long,new=short,
                band=int(valid),B=b,K=signatures,lower=low if valid else 0,
                better=int(short<long))


def levels(n,r):
    q=symbols(n,r)
    a=(r-1)/(n+3*(r-1))
    x=[3*a*(2**i-1) for i in range(q+1)]
    assert x[0]==0 and x[-2]<=1<x[-1]
    assert all(2*u+3*a==v for u,v in zip(x,x[1:]))
    return x


def region(x,t):
    # k in [-1,q]. For ordinary k, x[k] < t <= x[k+1].
    return bisect_left(x,t)-1


def admissible(x,left,right):
    # Exact intersection of (left,right) with a region (a,b].
    assert left<right
    for k in range(-1,len(x)):
        if k>=0 and x[k]>=right:
            continue
        if k+1<len(x) and x[k+1]<=left:
            continue
        lo=left if k<0 else max(left,x[k])
        hi=right if k+1==len(x) else min(right,x[k+1])
        assert lo<hi and region(x,(lo+hi)/2)==k
        if hi<right:
            assert region(x,hi)==k
        yield k


def receive(j,k,nonzero,g):
    # Return 0 for stays empty, 1 for receives, 2 for undecided.
    if j>k:
        return 0
    if j==k:
        return REMAIN
    # The second reading ranges in the open interval (center-g, center+g),
    # so thresholds at those endpoints are safe.
    if nonzero-g>=g:
        return 0
    if nonzero+g<=g:
        return 1
    raise AssertionError("Undecidable comparison")


def branch(n,r):
    x=levels(n,r)
    q=len(x)-1
    g=limit(n,r)/2
    counts=[0,0]
    direct=[0,0]
    left=[0,0]
    broad=0
    for i in range(q):
        for j in range(-1,q):
            # i is the receiver digit. j=-1 denotes a marked partner who
            # has the record. Otherwise the holder sits outside the pair.
            absent=int(j>=0)
            weight=2*r+n-2+absent*(r-1)
            u=r*(1-x[i])
            if absent:
                u+=r*(1-x[j])+r
            middle=2-u/weight/g
            options=list(admissible(x,middle-1,middle+1))
            assert options
            counts[absent]+=len(options)
            broad=max(broad,len(options))
            for k in options:
                # Independent construction of the full scalar sum. An
                # already decided site still transmits according to its bit.
                ones=int(i>=k)+absent+int(absent and j>=k)
                observed=ones*r/(n+ones*(r-1))
                got=receive(i,k,observed,g)
                assert got==1-absent or got==REMAIN
                direct[absent]+=int(got!=REMAIN)
                left[absent]+=int(got==REMAIN)
    assert all(c==a+b for a,b,c in zip(direct,left,counts))
    # An unresolved receiver has the specified digit at every stage.
    # A second distinct site cannot have that entire codeword.
    assert receive(-1,0,Q(0),g)==1
    assert receive(-1,0,2*r/(n+2*r-2),g)==0
    return dict(n=n,r=str(r),q=q,levels=q+1,letters=digits(n,q),active=counts[0],
                passive=counts[1],nowA=direct[0],nowB=direct[1],
                carryA=left[0],carryB=left[1],branches=broad)


def mixed(n,r):
    """Closed-loop check using actual sites, all holder and pair choices.

    Enumerate all first-stage output cells at every position. The public
    survivors depend on the emitted cell, not on a supplied correct history.
    Use sets of survivors to coalesce histories with the same future state.
    """
    x=levels(n,r)
    q=len(x)-1
    length=digits(n,q)
    codes=[tuple(j//(q**s)%q for s in range(length)) for j in range(n)]
    assert len(set(codes))==n
    g=limit(n,r)/2
    allsites=frozenset(range(n))
    patterns={}
    def possible(digits_of_empty,remote):
        tag=(digits_of_empty,remote)
        if tag not in patterns:
            den=(n-2)+2*r+remote*(r-1)
            num=r*(sum(1-x[u] for u in digits_of_empty)+remote)
            middle=2-num/den/g
            choices=[]
            for k in admissible(x,middle-1,middle+1):
                w=remote+sum(a>=k for a in digits_of_empty)
                answer=w*r/(w*r+n-w)
                choices.append((k,answer))
            patterns[tag]=choices
        return patterns[tag]
    examined=0
    finals=0
    events=0
    for a,b in it.combinations(range(n),2):
        for h in range(n):
            remote=int(h not in (a,b))
            empty=tuple(i for i in (a,b) if i!=h)
            states={allsites}
            for s in range(length):
                next_states=set()
                letters=tuple(codes[i][s] for i in empty)
                opts=possible(letters,remote)
                for current in states:
                    for k,answer in opts:
                        examined+=1
                        after=frozenset(i for i in current if codes[i][s]==k)
                        for i in empty:
                            if i in current:
                                reply=receive(codes[i][s],k,answer,g)
                                assert reply==(REMAIN if i in after else 1-remote)
                        next_states.add(after)
                states=next_states
            for current in states:
                assert len(current)<=1
                w=remote+sum(i not in current for i in empty)
                value=w*r/(w*r+n-w)
                for i in empty:
                    if i in current:
                        assert receive(-1,0,value,g)==1-remote
                        finals+=1
            events+=1
    assert events==n*math.comb(n,2)
    return dict(n=n,r=str(r),q=q,events=events,states=examined,finals=finals,
                words=len(patterns))


def enclosure(n,r):
    """Rational inequalities supporting the all-real argument.

    The five-site differences are maximized at the endpoint message assignments
    up to the stated bin errors. Test the coefficient and final inequalities.
    """
    assert n>=100*r>100
    n=Q(n)
    c=r-1
    z=c/(1000*r*n)
    m=Q(101,100)
    d=1+5*c/n
    assert d<=Q(105,100)
    assert z*r<1
    assert 2*m*m*d<3
    assert 2*(1-3/n)>m*d*d
    assert 3*(1-4/n)>2*m*d*d
    assert 2>d*d
    g=limit(n,r)
    scaled=r*c/n**2
    a=3*r/(n+3*c)-r/(n+2*c)
    b=2*r/(n+5*c)
    cost=3*r*z/n+4*r*c/(100*n**2)+2*c*z/n
    assert cost<=Q(45,1000)*scaled
    assert g-max(a,b)>Q(28,10)*scaled
    assert g-2*scaled>max(a+cost,b+cost,Q(11,10)*r/n)
    assert g-scaled/2>bound(n,r)
    return dict(n=int(n),r=str(r),spareA=int(10**10*(g-a-cost)/scaled),
                spareB=int(10**10*(g-b-cost)/scaled),
                uncertainty=int(10**10*cost/scaled))


def grade(reverse,write):
    for name,fn,points in [
            ("letters",branch,it.product(SIZES,RATIOS)),
            ("transcripts",mixed,it.product((4,5,6,8,12,16),RATIOS)),
            ("rate",cost,it.product(COSTS,(Q(2),Q(4)))),
            ("inequalities",enclosure,((k*math.ceil(100*r),r)
                for k in (1,10,10**4) for r in RATIOS+(Q(100001,100000),Q(10**6))))]:
        calls=list(points)
        out=[fn(n,r)for n,r in (calls[::-1] if reverse else calls)]
        if reverse:
            out.reverse()
        table("feedback_"+name,out,write)
        if name in ("letters","transcripts"):
            print(name,{k:sum(r[k] for r in out) for k in list(out[0])[
                (5 if name=="letters" else 3):]})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--reverse",action="store_true")
    args.add_argument("--write",action="store_true")
    flags=args.parse_args()
    start=time.monotonic()
    grade(flags.reverse,flags.write)
    print(round(time.monotonic()-start,4))

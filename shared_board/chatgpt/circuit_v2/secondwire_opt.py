"""SECONDWIRE. Exact choice of pivot at the second real exchange.

Write cost(e,j,k) relative to the size-k full priority with advance flags.
The pivot e is 1 or 2. Option j=0 means no low partner. Selecting j>=2
is possible in the first branch, j>=3 in the second.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
from hashlib import sha256
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w
from wakewire_tail import charge,finite
from secondwire import candidate


def cost(e,j,k):
    assert k>=2 and e in (1,2)
    assert not j or e<j<=k
    return w.regret(k,j) if e==1 else candidate(k,j)


def date_sum(e,m,q):
    """Expected cost conditional on a second execution with m dates remaining."""
    assert e in (1,2)
    r=1-q
    def tick(j,x):
        u=r**x
        p=x*q*r**(x-1) if x else F()
        return min(16*(1-u)-12*p,(16*j-28)*u)
    extra=tick(2,m) if e==1 else 4*(1-r**m)
    return extra+q*sum(comb(m-l-1,j)*q**j*r**(m-l-1-j)*tick(4-e+j,l)
                       for l in range(m) for j in range(m-l))


def dynamic(q):
    """Persistent unmerged actions, values merged at (pivot,execution,time left)."""
    r=1-q

    @lru_cache(None)
    def run(e,j,m):
        here=sum(comb(m,z)*q**z*r**(m-z)*cost(e,j,j+z) for z in range(m+1))
        wait=r**m*cost(e,0,j)+q*sum(r**d*run(e,j+1,m-d-1)[0] for d in range(m))
        u=r**m
        v=m*q*r**(m-1) if m else F()
        assert (here<=wait)==(16*(1-u)-12*v<=(16*(j+1-e)-28)*u)
        return min(here,wait),here<=wait

    @lru_cache(None)
    def offer(m):
        first=run(1,2,m)[0]
        second=q*sum(r**d*run(2,3,m-d-1)[0] for d in range(m))
        return first,second
    return run,offer


def choose(flags,run,offer):
    k=sum(flags)
    if k<2:return 0,0,0
    e=j=0
    for t,execute in enumerate(flags,1):
        if not execute:continue
        j+=1
        left=len(flags)-t
        if j==2:
            x,y=offer(left)
            e=1+int(y<x)
        if j>e and e and run(e,j,left)[1]:
            return e,j,cost(e,j,k)
    return e,0,cost(e,0,k)


def exhaustive(t,q,run,offer,reverse):
    total=F()
    for flags in product((1,0) if reverse else (0,1),repeat=t):
        e,j,r=choose(flags,run,offer)
        k=sum(flags)
        total+=q**k*(1-q)**(t-k)*r
    return total


def tree(t,q):
    """Nonmerged DP. No conditioning on a second execution in this calculation."""
    def walk(u,k,e):
        if u==t:
            return F() if k<2 else F(cost(e,0,k))
        stay=walk(u+1,k,e)
        def decide(pivot):
            wait=walk(u+1,k+1,pivot)
            if k+1<=pivot:return wait
            m=t-u-1
            choose=sum(comb(m,z)*q**z*(1-q)**(m-z)*cost(pivot,k+1,k+1+z)for z in range(m+1))
            return min(wait,choose)
        if k==0:yes=walk(u+1,k+1,0)
        elif k==1:yes=min(decide(1),decide(2))
        else:yes=decide(e)
        return (1-q)*stay+q*yes
    return walk(0,0,0)


def correction(t,q,offers):
    r=1-q
    return q*q*sum((t-m-1)*r**(t-m-2)*max(F(),-d)
                   for m,d in enumerate(offers[:max(0,t-1)]))


def proof_cut(q):
    """Returns L,M,positive rational bound on J2-J1 for every m>=M."""
    assert F()<q<1
    r=1-q
    w=0
    while 16*r**(w+1)>2:w+=1
    m=w+1
    while True:
        d=4-8*r**m-16*r**(w+1)
        for l in range(1,w+1):
            n=m-l-1
            high=min(n,int(1/r**l-F(1,4)))
            v=sum(comb(n,i)*q**i*r**(n-i) for i in range(high+1))
            d-=16*q*r**l*v
        if d>0:return w,m,d
        m*=2


def delta(m,q,reverse=False):
    """J2-J1. Exact scaled difference, positive when the first pivot is better."""
    a,b=q.numerator,q.denominator
    x,y=charge(m,a,b)
    value=4*(b**m-x)-min(y,4*x)
    for l in sorted(range(1,m),reverse=reverse):
        x,y=charge(l,a,b)
        if y<=4*x:continue
        n=m-l-1
        top=min(n,(y-4*x-1)//(16*x))
        v=(b-a)**n
        for i in range(top+1):
            value-=a*v*min(16*x,y-(4+16*i)*x)
            if i<top:
                v,k=divmod(v*(n-i)*a,(i+1)*(b-a))
                assert k==0
    return F(value,b**m)


def certified(q,reverse=False):
    l,m,d=proof_cut(q)
    gaps=[delta(z,q,reverse) for z in sorted(range(m),reverse=reverse)]
    if reverse:gaps.reverse()
    return gaps,l,m,d


def digest(p):
    return sha256(f"{p.numerator:x}/{p.denominator:x}".encode("ascii")).hexdigest()

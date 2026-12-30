"""PAIRWIRE. Exact noninteractive lengths between J and G.

Test integer counts two ways. Independently instantiate rational sender
levels, enumerate opposing pairs, and check strict and equal thresholds.
"""
import argparse
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table,closed
from pairwire_order import count as columns

ZERO=Q(0)
ONE=Q(1)


def width(b,d):
    # Recursion by adding the last coordinate.
    last=[1]
    for _ in range(d):
        new=[0]*(len(last)+b-1)
        for j,x in enumerate(last):
            for i in range(b):
                new[i+j]+=x
        last=new
    h=d*(b-1)//2
    assert len(last)==d*(b-1)+1 and sum(last)==b**d
    assert last==last[::-1] and max(last)==last[h]
    # Inclusion-exclusion on bounded compositions.
    check=sum((-1)**j*comb(d,j)*comb(h-j*b+d-1,d-1) for j in range(h//b+1))
    assert check==last[h]
    return check


def minimum(n,b):
    d=1
    while width(b,d)<n:
        d+=1
    assert d>=2 and width(b,d-1)<n<=width(b,d)
    assert d<=columns(n)
    return d


def setup(n,r):
    assert ONE<r and n>=100*r
    c=r-1
    a=n+2*c
    b=n+3*c
    g=2*r/a
    j=3*r/b-r/a
    mode,u,v,w=closed(n,r)
    assert mode=="high" and not v and j==u/w
    assert j>Q(r+1,n+c)
    assert n-3>4*(columns(n)-1)
    assert 2*r/j-a<2*c
    return j,g


def predecessor(n,r,level,s):
    c=r-1
    a=min(c,s)
    m=(r-s)/(n+2*c-a)
    assert 1>m+level
    return (2*r-c*m-level*(n+3*c-a))/(1-m-level)


def gap(n,r,s,t):
    # Decode directly from the weights and messages, without using P.
    i=max(ONE,r-s)
    p=max(ONE,r-t)
    u=(r-s)/i
    v=(r-t)/p
    assert 0<=u<=1 and 0<=v<=1
    low=i*u/(r+i+n-2)
    high=(i*u+p*v+r)/(r+i+p+n-3)
    return high-low


def plan(n,r,level):
    j,g=setup(n,r)
    assert j<level<g
    t=r
    seq=[t]
    while len(seq)<n:
        t=predecessor(n,r,level,t)
        assert t<min(r-1,seq[-1])
        if t<=0:
            break
        assert gap(n,r,seq[-1],t)==level
        seq.append(t)
        if len(seq)>20:
            raise RuntimeError("Use certified intervals for long iterates")
    assert len(seq)>=2
    # Reconstruct a feasible descending chain below the suprema.
    for bits in range(8,1025,8):
        step=1<<bits
        actual=[r]
        for _ in range(len(seq)-1):
            y=predecessor(n,r,level,actual[-1])
            k=(step*y.numerator-1)//y.denominator
            if k<0:
                break
            actual.append(Q(k,step))
        if len(actual)==len(seq):
            break
    assert len(seq)==len(actual)
    grid=actual[::-1]
    for i,s in enumerate(grid):
        for p,t in enumerate(grid):
            assert (gap(n,r,s,t)>level)==(i>p)
    return seq,grid,bits


def check_digital(n,r,level,grid,d):
    # Materialize one antichain, including every ordered address pair.
    b=len(grid)
    strings=[]
    k=d*(b-1)//2
    def visit(place,s):
        if len(strings)==n:
            return
        if len(place)==d:
            assert not s
            strings.append(place)
            return
        room=(d-1-len(place))*(b-1)
        for t in range(max(0,s-room),min(s,b-1)+1):
            visit((*place,t),s-t)
    visit((),k)
    assert len(set(strings))==n and all(sum(x)==k for x in strings)
    cross=[[gap(n,r,s,t) for t in grid] for s in grid]
    valid=[[x>level for x in row] for row in cross]
    tested=0
    for a in strings:
        for z in strings:
            if a!=z:
                assert any(valid[i][j] for i,j in zip(a,z))
                tested+=1
    return tested


def study(n,r,power):
    j,g=setup(n,r)
    delta=Q(1,10**power)
    level=j+delta*r*(r-1)/(n*n)
    assert level<g
    seq,x,bits=plan(n,r,level)
    b=len(x)
    d=minimum(n,b)
    tests=check_digital(n,r,level,x,d) if n<=256 else 0
    return dict(n=n,r=str(r),p=power,b=b,d=d,binary=columns(n),
                prior=width(b,d-1),capacity=width(b,d),bits=bits,
                tight=b-1,digits=b*b,pairs=tests)


def small(n,r):
    j,g=setup(n,r)
    corners=steps=ties=0
    levels=sorted({Q(i,10)*r for i in range(11)}|{r-1})
    boundaries=[j+(g-j)*w for w in (Q(1,1000),Q(2,5),Q(99,100))]
    for level in boundaries:
        for s,t in product(levels,repeat=2):
            corners+=1
            u=predecessor(n,r,level,s)
            assert (t<u)==(gap(n,r,s,t)>level)
            assert (t==u)==(gap(n,r,s,t)==level)
            if 0<=u<=r:
                assert gap(n,r,s,u)==level
                ties+=1
        # All chains on a separate coarse grid, counted by subsets.
        height=[1]*len(levels)
        for i,s in enumerate(levels):
            for k,t in enumerate(levels[:i]):
                if t<predecessor(n,r,level,s):
                    height[i]=max(height[i],1+height[k])
        exact=1
        for m in range(1,1<<len(levels)):
            steps+=1
            positions=[z for z in range(len(levels)) if m>>z&1]
            if all(height[a]<height[b] and
                   gap(n,r,levels[b],levels[a])>level
                   for a,b in zip(positions,positions[1:])):
                exact=max(exact,len(positions))
            else:
                assert not all(gap(n,r,levels[b],levels[a])>level
                               for a,b in zip(positions,positions[1:]))
        assert exact==max(height)<=len(plan(n,r,level)[0])
    return dict(n=n,r=str(r),test_pairs=corners,equalities=ties,subsets=steps)


def edge(n,r):
    # Rational endpoint solutions, including the lower weight endpoint.
    mode,u,v,w=closed(n,r)
    if mode=="middle":
        raise ValueError("tested here on rational optima")
    j=u/w
    if mode=="high":
        x=r
        rho=(x-1)/(2*(r+x+n-2))
        sends=[(x,ONE-rho**k) for k in range(n)]
    else:
        assert mode=="low"
        m=r+n-1
        ratio=1+(m-1)*(m+2*(r-1))/((n-3)*m)
        sends=[(ONE+(r-1)*ratio**(k+1-n),ONE)for k in range(n)]
    halves=[]
    for order in (sends,sends[::-1]):
        truth=[]
        for t,w in order:
            assert 1<=t<=r and 0<=w<=1
            lo=t*w/(r+t+n-2)
            truth.append([(r+t*w+x*v)/(r+t+x+n-3)-lo>j for x,v in order])
        halves.append(truth)
    a,b=halves
    solved=sum(a[i][p] or b[i][p] for i in range(n) for p in range(n))
    assert all((a[i][p] or b[i][p])==(i!=p) for i in range(n) for p in range(n))
    return dict(n=n,r=str(r),mode=mode,first=sum(map(sum,a)),second=sum(map(sum,b)),
                all=solved)


def run(write,reverse):
    regular=[(128,Q(17,16)),(200,Q(2)),(256,Q(2)),(512,Q(4)),(4096,Q(2)),
             (10000,Q(100)),(10**9,Q(2))]
    ends=[(n,r)for n,r in product((4,5,6,7,8,10,12,16,24,32,48,64),
        (Q(3,2),Q(2),Q(4),Q(9),Q(32)))if closed(n,r)[0]!="middle"]
    params=[(*pair,power) for pair in regular
            for power in (0,1,2,3,4,5,6,7,8,9,10,11,12,16)]
    for key,fn,specs,nkeys in [("map",study,params,3),
                               ("edge",edge,ends,3),("chain",small,regular,3)]:
        data=[fn(*z) for z in (reversed(specs) if reverse else specs)]
        if reverse:
            data.reverse()
        table("length_"+key,data,write)
        print(key,{k:sum(x[k]for x in data)for k in list(data[0])[-nkeys:]})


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

"""TILTSPLIT. Fixed-event projection gap and independent recombination audit."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import prod
from pathlib import Path
import argparse
import csv
import hashlib
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltpair import (WEIGHTS,NEW,choices,base,weightspectrum,scores,
                      optimum,raw,exact_box,pair_data,ppm,report)

PLUS=dict(O=((2,5),(1,3),(3,4),(1,1)),P=((1,2,7),(3,2),(4,1),(5,1)),Q=((1,)*3,)*5)


@lru_cache(maxsize=65536)
def convolve(x,y):
    weights=Counter()
    for i,a in x:
        for j,b in y:
            weights[i+j]+=a*b
    return tuple(sorted(weights.items()))


def score_splits(w,t):
    blocks=[((0,1),)]
    for weights,row in zip(w,t,strict=True):
        col=Counter()
        for wt,n in zip(weights,row,strict=True):
            col[n]+=wt
        site=tuple(sorted(col.items()))
        blocks += [convolve(d,site) for d in blocks]
    return blocks


@lru_cache(maxsize=131072)
def crossing(left,right,t):
    """Weights on each projected block, grouped by its score under the cut."""
    a={i:f*sum(g for j,g in right if j+i>t) for i,f in left}
    b={j:g*sum(f for i,f in left if j+i>t) for j,g in right}
    total=sum(a.values())
    assert total==sum(b.values())>0
    bad=sum(f*g for i,f in a.items() for j,g in b.items() if i+j<=t)
    return total,bad


def split_stats(blocks,t,k):
    full=(1<<k)-1
    assert len(blocks)==1+full
    total=sum(n for v,n in blocks[-1] if v>t)
    best=one=0
    for i in range((full+1)//2):
        _,bad=crossing(blocks[i],blocks[full^i],t)
        assert _==total and 0<=bad<total**2
        best=max(best,bad)
        if min(i.bit_count(),k-i.bit_count())==1:
            one=max(one,bad)
    return one,best


def literal(active,k):
    """Direct ordered pairs, no appeal to the score."""
    members={x for x,n in active}
    best=one=0
    for mask in product(range(2),repeat=k):
        bad=0
        for a,f in active:
            for b,g in active:
                z=tuple(a[i] if v else b[i] for i,v in enumerate(mask))
                if z not in members:
                    bad+=f*g
        if min(sum(mask),k-sum(mask))==1:
            one=max(one,bad)
        best=max(best,bad)
    return one,best


def one_site(active,k):
    """Count missing completions by conditional fibers, including equal scores."""
    total=sum(n for x,n in active)
    one=0
    for i in range(k):
        sites=Counter()
        rests=Counter()
        for x,n in active:
            sites[x[i]]+=n
            rests[x[:i]+x[i+1:]]+=n
        good=sum(sites[x[i]]*rests[x[:i]+x[i+1:]] for x,n in active)
        one=max(one,total**2-good)
    return one


@lru_cache(maxsize=65536)
def zrange(u):
    """Independent optimizer using bisection of the derivative polynomial."""
    p=[F(1)]
    for a in u:
        p=[x+y*a for x,y in zip(p+[0],[0]+p,strict=True)]
    def sign(z):
        return sum((i-1)*f*z**i for i,f in enumerate(p))
    if sign(F(1))<=0:
        return F(1),F(1)
    a,b=F(0),F(1)
    for _ in range(55):
        m=(a+b)/2
        k=sign(m)
        if k==0:
            return m,m
        if k<0:
            a=m
        else:
            b=m
    assert 0<a<b<1 and sign(a)<0<sign(b)
    return a,b


@lru_cache(maxsize=4096)
def cost_upper(x,terms=5):
    """Majorize -log(1-x) by summing through terms and bounding the rest."""
    assert 0<=x<1 and terms>=0
    return sum(x**i/i for i in range(1,terms+1))+x**(terms+1)/((terms+1)*(1-x))


def certified(u,spec,t,box,equal,wr):
    lb,ub=raw(spec,t)
    lo,hi=optimum(u)
    a,b=zrange(u)
    assert (wr==0)==box
    if equal:
        assert box and lb<=hi and ub>=lo
    elif box:
        assert ub<=lo
    else:
        y=b*b*wr
        for v in (0,5,10,20,40,80):
            if ub*(1+cost_upper(y,v))<lo:
                break
        else:
            raise ValueError((u,spec,t,lo,ub,wr,a,b))
    return (a*a*wr,b*b*wr)


def settings(tag,w):
    if tag=="Q":
        site=[(0,)+x for x in combinations_with_replacement(range(3),2)]
        return list(combinations_with_replacement(site,len(w)))
    if tag in NEW:
        return list(product(*[[(0,)+x for x in combinations_with_replacement(range(3),m-1)]
                               for m in NEW[tag]]))
    return list(product(*(choices(a) for a in w)))


def measure(tag,w,rev,old):
    words=base(w)
    grid=settings(tag,w)
    k=len(w)
    maxima=[F(0)]*3
    if rev:
        words.reverse()
        grid.reverse()
    tested=boxes=improved=brute=0
    for t in grid:
        seq=weightspectrum(words,t)
        spec=scores(seq)
        blocks=score_splits(w,t)
        assert blocks[-1]==spec
        for level,n in (spec[:-1][::-1] if rev else spec[:-1]):
            active=[(x,n) for x,n,j in seq if j>level]
            total=sum(n for x,n in active)
            one,best=split_stats(blocks,level,k)
            assert one==one_site(active,k)
            if len(active)<=4 and k<=4:
                assert (one,best)==literal(active,k)
                brute+=1
            u,supp,box=pair_data(w,active,t)
            assert box==(one==0)==(best==0)
            wr=F(best,total*total)
            vals=(wr,)+certified(u,spec,level,box,box and exact_box(t,supp,level),wr)
            maxima=[max(a,b) for a,b in zip(maxima,vals,strict=True)]
            tested+=1
            boxes+=box
            improved+=one<best
    if tag in old:
        row=old[tag]
        assert all(int(row[key])==v for key,v in
                   [('cuts',tested),('rectangles',boxes),('assignments',len(grid))])
    else:
        assert len(grid)==dict(O=625,P=2375,Q=252)[tag]
    assert 0<=improved<=tested-boxes
    if k<=3:
        assert not improved
    wmax,l,h=maxima
    a,b=ppm(l,h)
    assert b-a<=2
    return dict(grid=tag,sites=k,assignments=len(grid),cuts=tested,boxes=boxes,
                positive=tested-boxes,block_gain=improved,direct=brute,
                max_w_num=wmax.numerator,max_w_den=wmax.denominator,
                max_gap_lo_ppm=a,max_gap_hi_ppm=b)


def run(rev=False,write=False):
    path=HERE/"metrics"/"tiltcut_pair_001.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(
        "4206a97ff2e6b324689df17843ce43cb2860800fce78750ee53b3c822a13c147")
    old={r["grid"]:r for r in csv.DictReader(path.read_text("ascii").splitlines())}
    assert set(old)==set(WEIGHTS)|set(NEW)
    recent={j:tuple((1,)*n for n in v) for j,v in NEW.items()}
    tests=list({**WEIGHTS,**recent,**PLUS}.items())
    start=time.monotonic()
    result=[]
    for tag,w in (tests[::-1] if rev else tests):
        data=measure(tag,w,rev,old)
        result.append(data)
        print(tag,*list(data.values())[3:],flush=True)
        assert time.monotonic()-start<3600
    report("split",result,("grid",),write)
    for group in (old,PLUS):
        print({s:sum(r[s] for r in result if r["grid"] in group)
               for s in ("assignments","cuts","positive","block_gain","direct")})
    print("time",round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    a=parser.parse_args()
    run(a.reverse,a.write)

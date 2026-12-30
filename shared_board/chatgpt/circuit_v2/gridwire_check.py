"""GRIDWIRE. Exact integer and rational checks for the channel constructions."""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from smoothwire import roster
import gridwire as g
import gridwire_edge as e
import markwire_cases as c
import markwire_color as colors


def profile(cfg):
    checked=channels=used=0
    for j,book in enumerate(cfg.books,1):
        assert len(book.digit)==cfg.q<<(j-1)
        Q=((cfg.B<<(j-1))+cfg.singleton if j==cfg.T else cfg.q<<(j-1))
        assert len(set(book.digit))==Q
        for v,(z,u) in enumerate(zip(book.digit,book.idle,strict=True)):
            if cfg.idle:assert g.feasible(z,u,cfg.p)
            if book.short and v%cfg.q==cfg.B:
                assert (z,u)==(book.digit[cfg.B],book.idle[cfg.B])
            if cfg.singleton and j<cfg.T:
                if book.method=="literal":
                    assert z[0]==cfg.p*int(not v%cfg.q)
                else:assert sum(z)%2==int(v%cfg.q==cfg.B)
            here=g.send(cfg,j,v)
            there=g.send(cfg,j,v+(cfg.q<<(j-1)))
            for w,mark,idle in zip(z,there,here,strict=True):
                span=F(w,cfg.p)
                assert mark-idle==(2*span-1 if cfg.idle else span)
            checked+=1
            channels+=cfg.m
            used+=sum(u)
    assert cfg.p**cfg.m<Q<=(cfg.p+1)**cfg.m
    return checked,channels,used


def scenes(T,B,s,all_cases):
    q=B+s
    if q==2 and s:
        if all_cases:
            for w in roster(T):
                yield tuple(w)+(0,),c.forward(w+(0,),T)
        else:
            for w in c.paired(T):yield w,c.forward(w,T)
            for j in range(T+1):
                pairs=[(0,1) if j==i else (1,2) for i in range(T)]
                w=c.build(5,0,pairs)[0]
                yield w,c.forward(w,T)
        return
    first=[0,0,0]+[a for a in range(1,B) for i in range(2)]+[B]*s
    n=len(first)
    last=n-1
    series=[(i%n,(i+1)%n) for i in range(T)]
    for pairs in [series,series[::-1],[(1,last)]*T,
                  [(0,last) if t%2 else (1,3) for t in range(T)],
                  [(0,3)]*(T-1)+[(2,last)]]:
        yield colors.scenario(first,pairs,q)


def pulse(style):
    a=(1,-1)
    return lambda j,b: a[style] if style<2 else a[(j+b+style)%2]


def inspect(cfg,words,truth,style):
    alpha=F(999999,1000000)
    x,y=g.transmission(cfg,words,pulse(style),alpha)
    n=sum(w%cfg.q!=0 for w in words)
    count=0
    for j in range(1,cfg.T+1):
        path=g.combine(cfg,y[:j],x,n,alpha)
        totals,hits=path
        if cfg.singleton:
            sole=next(w//cfg.q for w in words if w%cfg.q==cfg.B)
            assert hits==[x*z for z in g.bits(sole,len(hits))]
        v=cfg.q<<(j-1)
        book=cfg.books[j-1]
        label=[book.digit[w%v] for w in words if w//v%2]
        assert len(label)==2
        assert totals[-1]==tuple(x*(a+b) for a,b in zip(*label,strict=True))
        for w,goal in zip(words,truth[j],strict=True):
            out=g.receiver(cfg,w,x,path)
            assert out==tuple(int(goal==i)*x for i in range(cfg.q))
            count+=1
    return count


def strict(T,m,B,s,d,worlds,patterns):
    cfg=g.plan(T,m,B,s,d)
    checked,channels,used=profile(cfg)
    answers=sum(inspect(cfg,w,h,style) for w,h in worlds for style in patterns)
    return dict(t=T,m=m,ordinary=B,single=s,idle=d,p=cfg.p,
                labels=checked,emissions=channels,baseline_ones=used,
                worlds=len(worlds),styles=len(patterns),scores=answers)


def boundary(T,m,d,worlds,patterns):
    k=T-1
    p=e.levels(k,m)
    scores=extra_checks=0
    for w,truth in worlds:
        for j in patterns:
            extra=10**18+3 if j==3 else 0
            out=e.simulate(w,k,m,d,pulse(j),extra)
            u=F(1,(len(w)+extra)**2*(p-1))
            assert out==[u*(2*t-1) for t in truth[-1]]
            scores+=len(out)
            extra_checks+=int(extra>0)
    return dict(t=T,m=m,idle=d,p=p,worlds=len(worlds),
                styles=len(patterns),scores=scores,empty=extra_checks)


def opponents(T,B,s,order):
    """All distinct partners in the repeated-symbol and singleton clique."""
    regular=[v for v in range((B+s)<<(T-1)) if v%(B+s)<B]
    if s:regular.append(B)
    assert len(regular)==(B<<(T-1))+s
    n=0
    for x0,x1 in order(combinations(sorted(regular),2)):
        colors.compete((2,)*(B-1)+(1,)*s,T,x0,x1,1)
        n+=1
    assert n==comb(len(regular),2)
    return dict(t=T,ordinary=B,single=s,clique=len(regular),pairs=n)


def run(reverse,write):
    begin=time.monotonic()
    def check():
        if time.monotonic()-begin>1800:raise RuntimeError("30 minute audit limit")
    def order(v):return list(v)[::-1] if reverse else list(v)
    def save(name,rows):
        fields=("t","m","ordinary","single","idle")
        table("grid_"+name,sorted(rows,key=lambda v:tuple(v.get(k,0) for k in fields)),write)
    index=[]
    edge=[]
    pairs=[]
    styles=order(range(4))
    for T in order(range(1,10)):
        binary=order(scenes(T,1,1,T<=3))
        if T>=2:
            for m,d in order(product(range(1,T),range(2))):
                if (T-1)%m:continue
                edge.append(boundary(T,m,d,binary,styles))
                check()
        if T<=6:
            jobs=[]
            for m in range(1,5):
                jobs.append((m,1,1,1))
                jobs.append((m,2,0,1))
                for B,s in ((2,1),(3,0)):
                    if T>=m+1+s:jobs.append((m,B,s,1))
                if m<=2 or T<=2:jobs.append((m,2,1,0))
            for m,B,s,d in order(jobs):
                group=binary if (B,s)==(1,1) else order(scenes(T,B,s,False))
                index.append(strict(T,m,B,s,d,group,styles))
                check()
            for B,s in order([(2,1),(3,1)]):
                pairs.append(opponents(T,B,s,order))
        print(T,len(index),len(edge),round(time.monotonic()-begin,3),flush=True)
    check()
    save("strict",index)
    save("edge",edge)
    save("mix",pairs)
    for seq in (index,edge,pairs):
        print({name:sum(t[name] for t in seq)
               for name in ("labels","emissions","worlds","scores","empty","pairs") if name in seq[0]})
    check()


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    args=p.parse_args()
    run(args.reverse,args.write)

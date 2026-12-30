"""MARKWIRE. Construct and replay sharpness checks for unmarked contributions."""
import argparse
from fractions import Fraction as F
import itertools as it
from math import comb
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire as m
import markwire_cases as c
import markwire_color as colors
import markwire_idle as idle
from pairwire import table
from smoothwire import roster


def paired(k):
    for w in c.paired(k):yield w
    # Exercise each possible first mark, with and without later contacts.
    for first in range(1,k+2):
        for repeat in range(2):
            pairs=[(0,2) if t==first or (repeat and t>first) else (1,3)
                   for t in range(1,k+1)]
            yield c.build(6,0,pairs)[0]


def idle_test(w,k):
    limit=F(999999,1000000*(1<<(k-1)))
    x=F(1,len(w))
    truth=c.forward(w,k)
    patterns=it.product((-1,1),repeat=k) if k<=3 else (
          [1]*k,[-1]*k,[1-2*(t%2) for t in range(k)],[-1+2*(t%2) for t in range(k)])
    scores=0
    for bits in patterns:
        values=idle.runprefix(w,k,limit,[bit*limit for bit in bits])
        for ref,out in zip(truth[1:],values,strict=True):
            assert out==tuple((2*b-1)*x for b in ref)
            scores+=len(out)
    return scores


def pad(t,T,u,v):
    opening,pairs=c.competing(t,u,v)
    rows=[]
    last=[]
    for a in (0,1):
        p=pairs+[(2,a)]+[(5,6)]*(T-t)
        w,o=c.build(7,opening,p)
        rows.append((w[2:],o[-1]))
        # No sample on the T+1st trade. At this event J and K are the
        # only sites whose rank relative to one another is used in the bound.
        z,actual=c.build(7,opening,p+[(3,1-a)])
        last.append((z[2:4],actual[-1]))
    assert rows[0][0]==rows[1][0] and sum(h==2 for _,h in rows)==1
    assert last[0][0]==last[1][0] and {h for _,h in last}=={2,3}


def corner(k):
    # Last trade scalar endpoint. Earlier reports are identical.
    for a in range(1<<(k-1)):
        opening,prefix=c.competing(k,a,a+1)
        reports=[]
        for s in (0,1):
            w,o=c.build(7,opening,prefix+[(2,s)])
            z=sum(idle.send(v,k,True) for v in w)
            reports.append((z+F(1-2*s,1<<(k-1)),int(o[-1]==2)))
        assert reports[0][0]==reports[1][0] and reports[0][1]!=reports[1][1]
    return 1<<(k-1)


def invent(q,k):
    if q==2:
        # Every ordered history of k pairs from 4 sites, a fixed opening.
        for p in it.product(it.combinations(range(4),2),repeat=k):
            yield (0,0,1,1),p
    elif q==3 and k<=2:
        for p in it.product(it.combinations(range(6),2),repeat=k):
            yield (0,0,1,1,2,2),p
    else:
        r=random.Random(q*2345+k)
        for _ in range(25):
            n=r.randrange(2*q,2*q+3)
            opening=[0]*(n-2*q)+list(range(q))*2
            r.shuffle(opening)
            yield opening,tuple(tuple(r.sample(range(n),2)) for _ in range(k))


def colored(q,k,opens,pairs,dimension,variable):
    words,trace=colors.scenario(opens,pairs,q)
    x=F(sum(v!=0 for v in opens),len(opens))/sum(v!=0 for v in opens)
    scores=0
    for pattern in range(2):
        h,rho=colors.sums(words,q,k,dimension,variable,x,F(999,1000),pattern)
        for w,b in zip(words,trace[-1],strict=True):
            want=tuple(x*(a==b) for a in range(q))
            if dimension==1:
                assert colors.scalar(w,q,k,h,x,rho)==want
                scores+=1
            if dimension==2:
                assert colors.vector(w,q,k,h,x,rho)==want
                scores+=1
    return scores


def run(reverse,write):
    begin=time.monotonic()
    def check():
        if time.monotonic()-begin>1800:raise RuntimeError("30 min audit limit")
    def order(values):return list(values)[::-1] if reverse else list(values)
    def save(tag,rows):
        data=sorted(rows,key=lambda r:(r["t"],r.get("alphabet"),r.get("d"),r.get("idle")))
        table("mark_"+tag,data,write)
    results=[]
    cases=[]
    contrasts=[]
    for t in order(range(1,13)):
        levels=1<<(t-1)
        pad_pairs=0
        if t<=8:
            for a,b in order(it.combinations(range(levels+1),2)):
                pad(t,t+3,a,b)
                pad_pairs+=1
            assert pad_pairs==comb(levels+1,2)
        worlds=[w+(0,) for w in roster(t)] if t<=3 else list(paired(t))
        scores=0
        for w in order(worlds):
            check()
            scores+=idle_test(w,t)
        results.append(dict(t=t,single_den=levels,boundaries=corner(t),
                            arrangements=len(worlds),scores=scores,pad=pad_pairs))
        for q in order(range(2,5)):
            if t<=6:
                n=q*levels
                pairs=0
                for a,b in order(it.combinations(range(n),2)):
                    colors.compete((2,)*(q-1),t,a,b,3)
                    pairs+=1
                assert pairs==comb(n,2)
                contrasts.append(dict(t=t,alphabet=q,clique=n,local_den=2*(n-1),
                                      any_den=n-1,contrasts=pairs))
            if t>(4 if q==2 else 6):continue
            menu=[(1,0),(1,1)]+([(2,0)] if t<=2 else [])
            for d,v in order(menu):
                decks=order(invent(q,t))
                scores=0
                for i,(opens,contacts) in enumerate(decks):
                    if i%25==0:check()
                    scores+=colored(q,t,opens,contacts,d,v)
                cases.append(dict(t=t,alphabet=q,d=d,idle=v,histories=len(decks),
                                  patterns=2,scores=scores))
        print(t,len(worlds),round(time.monotonic()-begin,3),flush=True)
    check()
    save("idle",results)
    save("color",cases)
    save("twins",contrasts)
    for seq in (results,cases,contrasts):
        print({name:sum(r[name] for r in seq) for name in
               ("pad","scores","boundaries","arrangements","histories","contrasts") if name in seq[0]})
    check()


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    args=p.parse_args()
    run(args.reverse,args.write)

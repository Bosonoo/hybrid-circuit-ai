"""Independent incidence and stopping checks for WAKEWIRE.

Read expected numbers from the archived tables. Count endpoint slots using
restricted-growth words. Propagate all possible origins by the current
permutation and apply the rule on columns, separately from shape enumeration.
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from math import comb
import argparse
import csv
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as logic
from pairwire import BASE


def read(name):
    with (BASE/("pairwire_wake_"+name+"_001.csv")).open(encoding="ascii")as f:
        return list(csv.DictReader(f))


def strings(k,limit=2):
    def grow(path,p):
        if len(path)==2*k:
            yield path
            return
        if len(path)-p<limit:
            for c in range(p):
                if len(path)%2==0 or path[-1]!=c:
                    yield from grow((*path,c),p)
        yield from grow((*path,p),p+1)
    yield from grow((),0)


def rank(mask,open_,b,terminal):
    # Compare only records of degree <= 3. b=0 means uncommitted.
    high=1<<b if b else 0
    if open_:
        if not mask:return (20,)
        if b and mask==high+2:return (8,)
        if terminal and mask.bit_count()==2 and mask%4==0:return (13,)
        return (-1,)
    if not mask:return (0,)
    cols=tuple(i for i in range(1,mask.bit_length()) if mask>>i&1)
    if mask&2:
        if len(cols)==3:return (16,cols)
        if mask==2:return (10,)
        if mask!=high+2:return (15,cols)
    if high and mask==high:return (7,)
    if high and len(cols)==2 and cols[0]!=1 and cols[1]==b:return (6,cols)
    if len(cols)==1:return (5,int(b>0 and mask==2*high),cols)
    return (2,cols)


def eligible(masks,out,b,terminal):
    score=[rank(c,False,b,terminal)for c in masks]
    values=sorted(score,reverse=True)
    for i,t in enumerate(out):
        opened=rank(masks[i],True,b,terminal)
        if t==i:
            yield opened>(values[0] if score[i]<values[0] else values[1])
        else:
            yield score[t]>opened and all(u<score[t] for j,u in enumerate(score)if j not in (i,t))


def direct(path,b,terminal):
    p=max(path)+1
    masks=[0]*p
    hit=[True]*p
    out=list(range(p))
    for i in range(0,len(path),2):
        a,c=path[i:i+2]
        j=i//2+1
        masks[a]|=1<<j
        masks[c]|=1<<j
        out=[a+c-v if v in (a,c) else v for v in out]
        if terminal and i+2<len(path):continue
        wins=eligible(masks,out,b if b<=j else 0,terminal)
        hit=[h and v for h,v in zip(hit,wins,strict=True)]
    return sum(hit)


def weights(k):
    total=Counter()
    forms=Counter()
    by=Counter()
    for x in strings(k):
        p=max(x)+1
        masks=tuple(sorted(tuple(t//2+1 for t,c in enumerate(x)if c==i) for i in range(p)))
        forms[masks]+=1
        order=2*k-p
        total[order]+=1
        for j in range(2,3+k):
            terminal=j==2+k
            b=k if terminal and k>1 else j if j<=k else 0
            a=direct(x,b,terminal)
            by[terminal,b,order]+=a-2
    assert {c:m for d,m,n,s,c in logic.shapes(k)}==forms
    assert total[2]==2*comb(k,2)+32*comb(k,3)+48*comb(k,4)
    assert all(o==2 or r==0 for (t,b,o),r in by.items())
    return {(t,b):v for (t,b,d),v in by.items()if d==2},sum(total.values())


def walk(reverse,limit=7):
    checked=0
    q=read("rules")
    for k in sorted(range(2,limit+1),reverse=reverse):
        actual,n=weights(k)
        checked+=n
        assert actual=={(row["task"]=="last",int(row["selected"])):int(row["third"])
                        for row in q if int(row["k"])==k}
    return checked


def free_arcs(T,q):
    """Third coefficients for two and three real dates via the exact results."""
    assert T in (2,3)
    if T==2:return (F(),)*4
    a=4*q**3
    best=-4*q**3
    before=best-4*q*q*(1-q)
    after=best-4*q**3
    return a,best,max(before,after),best-max(before,after)


def schedule(reverse):
    # One pass propagates reach probabilities under the tabulated threshold,
    # charging the uncensored loss at the terminal only.
    data=read("online")
    cuts={(int(p["t"]),F(p["q"]),int(p["j"])):int(p["left"]) for p in read("policies")}
    for row in data[::(-1 if reverse else 1)]:
        t,q=int(row["t"]),F(row["q"])
        reach={(0,0):F(1)}
        for m in reversed(range(t)):
            after=Counter()
            for (k,b),p in reach.items():
                after[k,b]+=p*(1-q)
                take=k>0 and b==0 and m<=cuts[t,q,k+1]
                after[k+1,k+1 if take else b]+=p*q
            reach=after
        assert sum(reach.values())==1
        loss=0
        for (k,b),p in reach.items():
            if k<2 or b==k:continue
            # Charge the difference in recurrence costs directly from the
            # calendar profiles, independent of the simplified regret code.
            unseen=4 if not b else -4
            extra=16*(k-2) if not b else 8+16*(k-b-1)
            loss+=p*(unseen+extra)
        assert loss==F(row["loss"])
        if 2<=t<=3:
            a=tuple(F(row[key]) for key in ("end","advance","whole","loss"))
            assert a==free_arcs(t,q)
    return len(data)


def main(opts):
    start=time.monotonic()
    print(walk(opts.reverse),"endpoint words",schedule(opts.reverse),"policies",
          round(time.monotonic()-start,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())

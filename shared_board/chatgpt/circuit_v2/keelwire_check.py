"""KEELWIRE. Exhaustive tests of the component guarantees and their weights."""
from collections import Counter
from math import perm
from time import monotonic
from pathlib import Path
import sys
import argparse
from fractions import Fraction as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import keelwire as k
import shoalwire as g


def counts(t,reverse):
    modes=list(k.modes(t))
    cases=g.calendars(t)
    result={m:Counter() for m in modes}
    measured={m:Counter() for m in modes}
    hist=Counter()
    executed=0
    for z in cases[::(-1 if reverse else 1)]:
        mult=g.orders(t,z)
        hist[len(z)]+=mult
        for mode in modes[::(-1 if reverse else 1)]:
            c=k.warranty(t,z,mode)
            result[mode][len(z)]+=mult*c
            a=len(k.survive(t,z,mode))
            assert a>=c
            measured[mode][len(z)]+=mult*a
            executed+=1
    rows=[]
    def total(h,n):
        return F(sum(co*perm(n,v)for v,co in h.items()),(n*(n-1))**t)
    for mode in modes:
        task,p,b=mode
        pred=k.inc(t,mode)
        # Both numerators are polynomials of degree at most 2t. Agreement
        # at these distinct sizes proves the same identity for all n>=2.
        grid=sorted([*range(2,2*t+3),512*t,1024*t*t],reverse=reverse)
        strict=0
        for n in grid:
            assert total(hist,n)==1
            value=total(result[mode],n)
            observed=total(measured[mode],n)
            assert value==k.expected(t,n,pred),(t,n,mode,value,pred)
            assert 0<=value<=observed
            strict+=int(value<observed)
            if n>=512*t:
                lo,hi=k.interval(t,n,mode)
                assert lo<=value<=observed<=hi
        n=512*t
        rows.append(dict(k=t,task=task,pivot=p,low=b,types=len(cases),
            partitions=sum(hist.values()),populations=len(grid),strict=strict,
            n=n,warranty=str(total(result[mode],n)),actual=str(total(measured[mode],n))))
    print(t,len(cases),len(modes),executed,flush=True)
    return rows


def main(args):
    t=monotonic()
    rows=[]
    for i in sorted(range(2,7),reverse=args.reverse):
        rows.extend(counts(i,args.reverse))
    rows.sort(key=lambda r:(r['k'],r['task'],r['pivot'],r['low']))
    table("keel_incidence",rows,args.write)
    print(sum(r["types"] for r in rows),"mode-by-type",sum(r["populations"] for r in rows),
          "polynomial comparisons",round(monotonic()-t,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())

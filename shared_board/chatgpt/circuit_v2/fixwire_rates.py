"""FIXWIRE. Direct labelled replay of the priority rules and finite-size rates."""
from fractions import Fraction as F
from itertools import product,combinations
from math import comb
from pathlib import Path
import argparse
import time
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixwire import units,table
from fixwire_audit import read,coefficients


def values(n):
    assert n>=2
    two=read("two")
    last=read("best")
    m=comb(n,2)
    top=1-F(2*(n-2),n*n)
    delta=F(n-1,m*m)
    s={r["key"]:F(units(tuple(int(r["d"+str(j)]) for j in range(5)),n),4*m*m)
        for r in two}
    t={r["prefix"]:F(units(coefficients(r),n),8*m**3)for r in last}
    assert set(t)=={"end","1323","3212","2131","2133"}
    assert s["1323"]==s["3212"]==top and s["2131"]==top-delta
    assert s["2133"]<=top and max(s.values())==top
    assert t["1323"]==t["3212"] and t["2133"]<=t["1323"]
    assert t["end"]-t["2131"]==F((n-1)*(n*n-n-1),m**3)
    assert t["2131"]-t["3212"]==F((n-1)*(n*n-9*n+12),2*m**3)
    return top,delta,t["end"],t["3212"],t["2131"]


def boundary(n):
    assert n>=8
    return F(n*(n-1),2*(n-2)*(n-3))


def curve(n,q):
    assert n>=8 and F(0)<q<=1
    top,d,end,a,b=values(n)
    r=q*q*(1-q)
    def total(two,last):
        # When the final flag is false first-pair scores can be held.
        return 1-3*r-q**3+r*(2*top+two)+q**3*last
    final=total(top,end)
    front=total(top,a)
    wait=total(top-d,b)
    shared=max(front,wait)
    switch=boundary(n)
    assert (front>wait)==(q<switch) and (front==wait)==(q==switch)
    assert 1>=final>shared
    touched=1-(1-2*q/n)**3
    conditional=lambda u:1-(1-u)/touched
    return dict(n=n,q=str(q),switch=str(switch),decision="early" if q<switch else
                "late" if q>switch else "both",last=str(final),all=str(shared),
                difference=str(final-shared),last_move=str(conditional(final)),
                all_move=str(conditional(shared)))


def priority(order,cuts):
    return tuple(2*int(c)+1 for c in cuts),(0,)+tuple(2*(order.index(str(x))+1)
                            for x in range(1,len(order)+1))


def simulate(n,early,last,reverse):
    # No public mean or other history reaches this scoring rule. The
    # dictionary maps only the local initial flag and mark pattern.
    pairs=list(combinations(range(n),2))
    if reverse:pairs.reverse()
    A,B=priority(early[:3],"300"+early[3])
    U,V=priority(last["order"],last["cuts"])
    pprev=pnow=pall=0
    for (i,j),(l,h),(a,b) in product(pairs,repeat=3):
        status=[0]*n
        status[i]=status[j]=1
        status[l]+=2
        status[h]+=2
        owner=j if i==0 else 0
        if owner==l:owner=h
        elif owner==h:owner=l
        scores=[A[status[0]]]+[B[v] for v in status[1:]]
        ok=all(k==owner or scores[owner]>s for k,s in enumerate(scores))
        pprev+=ok
        status[a]+=4
        status[b]+=4
        if owner==a:owner=b
        elif owner==b:owner=a
        scores=[U[status[0]]]+[V[v] for v in status[1:]]
        done=all(k==owner or scores[owner]>s for k,s in enumerate(scores))
        pnow+=done
        pall+=ok and done
    m=comb(n,2)
    return dict(n=n,head=early,last=last["prefix"],three=m**3,
                penultimate=pprev,terminal=pnow,through=pall)


def direct(inv):
    result=[]
    for n in sorted(range(2,9),reverse=inv):
        top,d,end,a,b=values(n)
        for row in sorted(read("best"),key=lambda v:v["prefix"],reverse=inv):
            key=row["prefix"]
            head="3212"if key=="end" else key
            result.append(out:=simulate(n,head,row,inv))
            q=next(t for t in read("two") if t["key"]==head)
            spec=F(units(tuple(int(q["d"+str(k)]) for k in range(5)),n),4*comb(n,2)**2)
            assert out["penultimate"]==out["three"]*spec
            which="terminal" if key=="end" else "through"
            predicted=F(units(coefficients(row),n),8)
            assert out[which]==predicted
    return sorted(result,key=lambda v:(v["n"],v["last"]))


def main(opts):
    start=time.monotonic()
    rates=[]
    for n in (8,9,10,12,16,24,32,48,64,96,192,384,768,1536):
        for q in sorted({F(1,4),F(1,2),F(3,4),F(1),boundary(n)}):
            rates.append(curve(n,q))
    table("fix_rates",rates,opts.write)
    out=direct(opts.reverse)
    table("fix_labelled",out,opts.write)
    print(len(rates),"rates",sum(t["three"]for t in out),"policy checks",
          round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Require assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    main(p.parse_args())

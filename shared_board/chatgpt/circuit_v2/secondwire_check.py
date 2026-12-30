"""SECONDWIRE. Corrected coefficients for independent flags and an infinite tail."""
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import secondwire_opt as a
from wakewire_verify import read
from wakewire_tail import approach
from secondwire_example import counter


RATES=list(map(F,("1/20","1/10","1/5","1/4","1/2","3/4","9/10","1")))


def band(q,rev):
    if q==1:return ([],[],[])
    values,l,m,d=a.certified(q,rev)
    cases=[]
    for i,v in enumerate(values):
        cases.append(dict(q=str(q),left=i,delta=str(v),pivot=2 if v<0 else 1,
                          tie=int(v==0)))
    count=sum(v<0 for v in values)
    proof=[dict(q=str(q),l=l,m=m,lower=str(d),better=count)]
    assert d>0 and all(a.delta(j,q,rev)>=d for j in range(m,m+3))
    return cases,proof,values


def verify(q,rev,values):
    run,offer=a.dynamic(q)
    old={int(r["t"]):r for r in read("online") if F(r["q"])==q}
    tlist=[*range(1,13),16,24]
    z=[]
    for t in sorted(tlist,reverse=rev):
        cost=earlier=F()
        for left in range(t-1):
            first,second=offer(left)
            assert a.date_sum(1,left,q)==first and a.date_sum(2,left,q)==second
            if q<1:assert second-first==a.delta(left,q,rev)
            chance=(t-left-1)*q**2*(1-q)**(t-left-2)
            cost+=chance*min(first,second)
            earlier+=chance*first
        gap=earlier-cost
        assert gap==a.correction(t,q,values)
        if old:assert earlier==F(old[t]["loss"])
        if t<=12:assert cost==a.exhaustive(t,q,run,offer,rev)==a.tree(t,q)
        k=range(t+1)
        def avg(end):
            return sum(a.comb(t,i)*q**i*(1-q)**(t-i)*a.w.third(i,i,end)for i in k)
        last,advance=avg(True),avg(False)
        if t<=3 or q>=F(1,2):assert gap==0
        z.append(dict(t=t,q=str(q),end=str(last),advance=str(advance),
                      first=str(earlier),saved=str(gap),loss=str(cost),whole=str(advance-cost)))
    return z


def longer(q,rev,values):
    grid=[]
    if q in (1,F(1,5),F(1,20)):return grid
    previous={int(r["t"]):r for r in read("large") if F(r["q"])==q}
    scale=10**12
    for t in sorted(previous,reverse=rev):
        old=a.finite(t,q,rev)
        savings=a.correction(t,q,values)
        now=old-savings
        assert old>=now>=0 and a.digest(old)==previous[t]["digest"]
        h,approx=approach(t,q)
        grid.append(dict(t=t,q=str(q),h=h,true12=int(now*scale//1),
                         saved12=int(savings*scale//1),positive=int(savings>0),
                         approx12=int(approx*scale//1),error12=int((now-approx)*scale//1),
                         digest=a.digest(now)))
    return grid


def main(args):
    now=monotonic()
    online=[]
    policy=[]
    certs=[]
    large=[]
    counter(args.reverse)
    for q in sorted(RATES,reverse=args.reverse):
        cases,proof,v=band(q,args.reverse)
        online.extend(verify(q,args.reverse,v))
        policy.extend(cases)
        certs.extend(proof)
        large.extend(longer(q,args.reverse,v))
    for name,rows in (("online",online),("policy",policy),("cuts",certs),("large",large)):
        table("second_"+name,sorted(rows,key=lambda r:(F(r["q"]),r.get("left",r.get("t",0)))),args.write)
    print(len(online),"grids",sum(F(x["saved"])>0 for x in online),"changed",len(policy),
          "answers",len(large),"long trials",round(monotonic()-now,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())

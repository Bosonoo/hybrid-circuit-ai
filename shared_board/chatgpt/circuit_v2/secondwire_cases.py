"""SECONDWIRE. Omitted pivot, charged calendars and independent projection checks."""
from collections import Counter
from itertools import permutations
from math import comb
from pathlib import Path
from time import monotonic
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondwire as s
import wakewire_proof as p
from pairwire import table


def cost_code(k,low,d,kind,dates):
    """Deficit in origins before oriented multiplicity. Only pivot two cases."""
    if d<2:return 0
    if kind=="repeat":
        if 2 not in dates or dates==(1,2):return 2
        if dates[1]!=low:return 4
        return 2*int(k==low)
    if kind not in ("hub","chain") or 2 not in dates:return 0
    if 1 in dates:
        j=max(dates)
        if kind=="hub":return int(j!=(low or 3))
        c=dates[1]
        return int((c==2 and j==low) or (c==j and j!=low))
    if kind=="hub":return 0
    _,j,r=sorted(dates)
    c=dates[1]
    if low==r:return 0
    if c==r:return 1
    if c==2:return int(j!=low)
    return int(low==j and r!=j+1)


def shapes(k,rev):
    if not rev:return s.w.shapes(k)
    return reversed(list(s.w.shapes(k)))


def schedules(rev):
    rows=[]
    for k in sorted(range(2,13),reverse=rev):
        for b in sorted([0,*range(3,k+1)],reverse=rev):
            deficits=Counter()
            n=0
            for d,weight,kind,dates,cols in shapes(k,rev):
                ok=s.survive(k,cols,b)
                loss=2+2*(kind=="repeat")-len(ok)
                assert loss==cost_code(k,b,d,kind,dates),(k,b,kind,dates,ok)
                n+=1
                if kind=="repeat":
                    label="repeated"
                elif 1 in dates:
                    label="mixed"
                else:label="same"
                deficits[label]+=weight*loss
            base=2*k*(k-1)-s.w.third(k,k)
            cost=s.candidate(k,b)
            assert n==1+2*comb(k,2)+4*comb(k,3)+3*comb(k,4)
            assert sum(deficits.values())==base+cost
            assert deficits["mixed"]==(16*(k-2)-8 if k>2 else 0)
            if k>2:
                assert cost==((4+s.w.regret(k-1,b-1)) if b else (4+s.w.regret(k-1,0)))
            rows.append(dict(k=k,low=b,cases=n,repeated=deficits["repeated"],
                             mixed=deficits["mixed"],same=deficits["same"],
                             best=base,extra=cost,coefficient=s.w.third(k,k)-cost))
    return sorted(rows,key=lambda x:(x["k"],x["low"]))


def projected(rev):
    """Use relaxed candidates. Ignore the opening variable and every irrelevant site."""
    out=Counter()
    total=0
    for extra in ((1,0)if rev else (0,1)):
        objects=p.projections(extra)
        joins,twins,paths,star=objects
        for order in permutations(sorted(range(1,8+extra),reverse=rev)):
            total+=1
            group=p.record(order,extra,objects)
            if not group:continue
            weights={v:i for i,v in enumerate(order)}
            _,pivot,second,high,low,before=group
            assert pivot in (1,2,4)
            if pivot==4:
                # The two joins demand that both 1 and 2 were the unique
                # highest singleton type on their disjoint common prefix.
                for i in (1,2):assert i in p.candidates(weights,joins[i,4])
                result="incompatible"
            elif pivot==1:result="first"
            else:
                assert set(p.candidates(weights,joins[1,2]))=={1,2}
                assert before==1 and high+low==4
                if high:
                    # Origins of date 1 already lost at date 2.
                    assert len(p.candidates(weights,paths[4],(1,5)))<=1
                    if second!=4:assert len(p.candidates(weights,star))<=1
                    result="high2" if second==4 else "high"
                else:
                    assert second==4 and len(p.candidates(weights,paths[2]))<=1
                    result="low"
            out[extra,result]+=1
    assert total==45360 and sum(out.values())==2430
    return [dict(extra=d,kind=t,orders=n) for (d,t),n in sorted(out.items())]


def main(args):
    now=monotonic()
    grid=projected(args.reverse)
    rows=schedules(args.reverse)
    table("second_cases",rows,args.write)
    table("second_projected",grid,args.write)
    print(len(grid),"orders groups",len(rows),"schedules",
          sum(r["cases"]for r in rows),"cases",round(monotonic()-now,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    main(parser.parse_args())

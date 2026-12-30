"""ODDSWIRE. Export and verify rational witnesses and partition certificates."""
from collections import Counter
from fractions import Fraction as F
from time import monotonic
from pathlib import Path
import sys
import csv
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
import oddswire as o
import oddswire_limit as v
import secondwire_opt as s


def test_values(reverse):
    """Compare with the independent conditional sums from SECONDWIRE."""
    values={F(i,100) for i in range(1,100)}
    values.update([F(1,10000),F(1,1000),F(9999,10000),*o.root()[2:]])
    count=0
    rows=[]
    for q in sorted(values,reverse=reverse):
        w=q/(1-q)
        diffs=[]
        for m in sorted(range(23),reverse=reverse):
            e=o.delta(m,w)
            assert e==s.delta(m,q,reverse)
            if m in (2,9,20,22):assert e==s.date_sum(2,m,q)-s.date_sum(1,m,q)
            count+=1
            diffs.append((m,e))
        di=dict(diffs)
        signs=''.join('+'if di[i]>0 else '-' if di[i]<0 else '='for i in range(23))
        # Keep exported cells numeric at the start.
        rows.append(dict(q=str(q),signs='m'+signs))
    path=Path(__file__).resolve().parent/'metrics'/'pairwire_second_policy_001.csv'
    old=list(csv.DictReader(path.read_text(encoding='ascii').splitlines()))
    for row in old[::(-1 if reverse else 1)]:
        q=F(row["q"])
        assert o.delta(int(row["left"]),q/(1-q))==F(row["delta"])
    print("Checked",count,"values and",len(old),"archived policy entries")
    return sorted(rows,key=lambda row:F(row["q"]))


def witness_rows(reverse):
    c,bound,lo,hi=o.root(reverse)
    x,y=v.witnesses(reverse)
    assert bound>F(5,2)
    assert x>F(65,10000)and y<-F(15,1000)
    assert o.sign(11,o.L,o.H)==1
    return [dict(test="derivative",side="lower",value="5/2",proof=str(bound)),
            dict(test="threshold",side="lower",value=str(lo),proof="negative"),
            dict(test="threshold",side="upper",value=str(hi),proof="positive"),
            dict(test="small_positive",side="lower",value="13/2000",proof=str(x)),
            dict(test="small_negative",side="upper",value="-3/200",proof=str(y)),
            dict(test="middle_pos",side="lower",value="0",proof="positive")]


def main(args):
    t=monotonic()
    rev=args.reverse
    edges=o.certificates(rev)
    assert Counter(r['test']for r in edges)==Counter(small=466,middle=151,upper=409)
    tab=[dict(degree=i,coefficient=c)for i,c in enumerate(o.polynomial())]
    stats=witness_rows(rev)
    limits=v.roots(rev)
    checks=test_values(rev)
    for name,data in (('boxes',edges),('coeff',tab),('bounds',stats),
                      ('roots',limits),('sample',checks)):
        table("odds_"+name,data,args.write)
    print("Verified in",round(monotonic()-t,3),"s")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    z=argparse.ArgumentParser(description=__doc__)
    z.add_argument("--write",action="store_true")
    z.add_argument("--reverse",action="store_true")
    main(z.parse_args())

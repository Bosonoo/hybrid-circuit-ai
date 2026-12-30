"""FADEWIRE. Compare sufficient tail bounds with coefficient and finite evidence."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fadewire_bound as b
import pinwire_grade as grade
from pairwire import table


def final(group,write):
    with (Path(__file__).parent/"metrics"/("pairwire_fade_"+group+"_001.csv")).open(encoding="ascii") as f:
        rows=grade.index(csv.DictReader(f),"seed arm cold r")
    seeds=list(range(1,4) if group=="dev" else range(101,113))
    assert len(rows)==len(seeds)*2*2*4
    summaries=[]
    for cold in (0,1):
        name="cold_" if cold else ""
        base=grade.index(grade.read(group,name+"contrast"),"seed arm r k")
        trials=(grade.read(group,"cold_finite") if cold else
                [v for i in range(1,5) for v in grade.read(group,"finite_"+str(i))])
        panels=grade.index(trials,"seed arm r n j")
        for arm in ("slots","tied"):
            for r in range(1,5):
                widths=grade.widths(r,cold)
                exponents=[]
                checked=0
                positive=0
                for seed in seeds:
                    row={k:int(v) for k,v in rows[seed,arm,cold,r].items() if k!="arm"}
                    ref=row["biaslo"],row["biashi"]
                    gap=row["low"],row["high"]
                    prev=row["prevlow"],row["prevhigh"]
                    known=grade.interval(base[seed,arm,r,-1])
                    side=b.status(ref)
                    assert b.inside(ref,gap)
                    assert b.status(known)==side==row["sign"]!=0
                    assert max(known[0],ref[0])<=min(known[1],ref[1])
                    positive+=int(side==1)
                    e=row["exponent"]
                    assert 2<=row["probes"]<=10
                    if not e:
                        assert b.status(gap)==0 and not row["checked"]
                        continue
                    assert b.START<=e<=b.LAST and b.status(gap)==side
                    assert row["checked"]==int(e>b.START)
                    if e>b.START:
                        assert b.status(prev)==0 and b.inside(gap,prev)
                    else:assert prev==(0,0)
                    exponents.append(e)
                    for n in widths:
                        if n<(1<<e):continue
                        hits=0
                        for j in range(1<<r):
                            t=panels[seed,arm,r,n,j]
                            real=Fraction(t["reference"])*(-1)**j.bit_count()
                            assert int(t["pair"])==(side==(-1)**j.bit_count())
                            assert side*real>Fraction(1,1000000)
                            # Decimal data have only 28 printed significant digits.
                            pad=Fraction(1,10**25)
                            assert Fraction(gap[0],b.S)-pad<=real<=Fraction(gap[1],b.S)+pad
                            hits+=int(t["pair"])
                            checked+=1
                        assert hits*2==1<<r
                v=sorted(exponents)
                summaries.append(dict(cold=cold,arm=arm,r=r,cases=len(seeds),positive=positive,
                    decided=len(v),minimum=min(v,default=0),maximum=max(v,default=0),
                    median2=int(2*statistics.median(v)) if v else 0,compared=checked))
    table("fade_"+group+"_summary",summaries,write)
    print(len(rows),"cases",sum(t["decided"] for t in summaries),"resolved",
          sum(t["compared"] for t in summaries),"covered finite history comparisons")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("dev","rep"))
    parser.add_argument("--write",action="store_true")
    opt=parser.parse_args()
    final(opt.group,opt.write)

"""Recount masked grades without opening any stories."""
from pathlib import Path
import csv
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingcopy as r


def read(k):
    file=Path(__file__).resolve().parent/"metrics"/("facingcopy_"+k+".csv")
    if not file.exists():return []
    with file.open(encoding="utf8",newline="")as f:
        return [{a:int(b)if b.lstrip("-").isdigit()and len(b)<=4 else b for a,b in z.items()}for z in csv.DictReader(f)]


def test():
    assert not sys.flags.optimize
    dummy=[dict(seed=1,sheet=j,arm=a,**r.scores(x*6+"000")) for j in range(1,11)\
           for a,x in zip(r.ARMS,"01200")]
    assert all(d["passed"]for d in r.totals(dummy,1)[1])
    rows=read("rows")
    summaries=[]
    contrasts=[]
    assert rows or not (read("summary") or read("decision"))
    for i in (1,2,3):
        part=[x for x in rows if x["seed"]==i]
        if not part:continue
        assert len({z["setup"]for z in part})==1
        for n,(form,j,d)in enumerate(r.SITES,1):
            seq=[z for z in part if z["sheet"]==n]
            assert {x["arm"]for x in seq}==set(r.ARMS)and {x["label"]for x in seq}==set("ABCDE")
            assert len({x["marks"]for x in seq})==1
            seen={}
            for x in seq:
                assert (x["form"],x["j"],x["d"])==(form,j,d)
                s=r.scores("".join(str(x[k])for k in r.DIM+r.WARN))
                assert all(x[k]==v for k,v in s.items()) and seen.setdefault(x["article"],s)==s
        a,b=r.totals(part,i)
        summaries.extend(a)
        contrasts.extend(b)
    assert len(rows)==5*len(summaries)
    assert summaries==read("summary")and contrasts==read("decision")
    print("FACINGCOPY",len(rows),"stories",sum(z["passed"]for z in contrasts),"passing comparisons")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",required=True,action="store_true")
    p.parse_args()
    test()

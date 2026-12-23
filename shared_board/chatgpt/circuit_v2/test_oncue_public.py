"""ONCUE standard-library public probability and threshold checks."""
from pathlib import Path
import argparse
from collections import defaultdict
import csv
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from oncue_totals import counts


def read(label):
    def value(x):
        if re.fullmatch(r"-?[0-9]{1,8}",x):return int(x)
        if re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?(?:e[-+]?[0-9]+)?",x)and len(x)<40:return float(x)
        return x
    root=Path(__file__).resolve().parent/"metrics"
    result=[]
    for j,path in enumerate(sorted(root.glob(f"oncue_{label}_[0-9][0-9].csv")),1):
        assert path.name.endswith("_%02d.csv"%j)
        with path.open(encoding="utf8",newline="")as f:
            data=[{a:value(b)for a,b in z.items()}for z in csv.DictReader(f)]
        assert 0<len(data)<=550
        result+=data
    return result


def test():
    assert not sys.flags.optimize
    t=defaultdict(list,rows=read("rows"))
    exams=read("study")
    proofs=read("proofs")
    seen=set()
    for s in exams:
        i=s["seed"]
        assert i in (1,2,3)and i not in seen
        seen.add(i)
        assert all(len(s[k])==64 for k in ("net","lines","context","source","exam","replay"))
        meta=[v for v in proofs if v["seed"]==i]
        assert len(meta)==len({(r["block"],r["edit"],r["form"])for r in meta})==108
        assert len({r["prefix"]for r in meta})==12
        counts(t,i)
    assert len(t["rows"])==1152*len(seen)
    assert len(proofs)==108*len(seen)
    for label in ("panels","effects","decision"):
        data=read(label)
        assert len(data)==len(t[label])
        for p,q in zip(data,t[label]):
            assert set(p)==set(q)
            assert all(math.isclose(p[k],v,abs_tol=1e-12,rel_tol=1e-12)if isinstance(v,float)
                       else p[k]==v for k,v in q.items())
    print("ONCUE",len(exams),"seeds",len(t["rows"]),"starts",sum(x["first"]for x in t["decision"]),"passes")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",required=True,action="store_true")
    parser.parse_args()
    test()

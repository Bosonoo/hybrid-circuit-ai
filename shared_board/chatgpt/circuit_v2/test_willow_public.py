"""Recompute the WILLOW effects. Verify endpoint classifications against WICKER."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import willow_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def load(k,study="willow"):
    out=[]
    for j,f in enumerate(sorted(ROOT.glob(study+"_"+k+"_[0-9][0-9].csv")),1):
        assert f.name.endswith(f"_{j:02d}.csv")
        with f.open(newline="",encoding="utf8")as fd:
            z=[{k:int(v)if v.lstrip("-").isdigit()and len(v)<11 else v for k,v in x.items()}for x in csv.DictReader(fd)]
        assert 0<len(z)<=(1700 if study=="willow"else 1900)
        out.extend(z)
    return out


def test():
    assert not sys.flags.optimize
    prior={(x["seed"],x["arm"],x["panel"],x["j"]):x for x in load("receipts","wicker")
           if x["panel"]in ("common","novel") and x["mode"]=="ordinary"}
    runs=load("runs")
    proofs=load("proofs")
    expected=sum((1 if r["arm"]=="gru"else 3)*16*24 for r in runs)
    assert runs and len(proofs)==expected
    seen=set()
    for z in proofs:
        i,a,n,j,m=z["seed"],z["arm"],z["code"],z["j"],z["mode"]
        assert (i,a,n,j,m) not in seen
        seen.add((i,a,n,j,m))
        assert 0<=n<16 and j in range(24) and m in t.MODES
        if n in (0,15)and m=="live":
            assert z["logits"]==prior[i,a,"novel"if n else "common",j]["record"]
    data=defaultdict(list,cases=load("cases"))
    assert len(data["cases"])==expected*4
    for z in data["cases"]:
        assert all(0<=z[k]<16 for k in ("jobs","tools","signals"))
        assert all(0<=z[k]<=4000000 for k in ("good","bad"))
        assert 0<=z["favours"]<=4
    for r in runs:
        i,a=r["seed"],r["arm"]
        t.summarise(data,i,a)
    for key in ("panels","change","parts","decision"):assert data[key]==load(key),key
    print("WILLOW",len(runs),"fits",len(data["cases"]),"arrangements including interventions",
          sum(z["priority"]for z in data["decision"]),"query leads")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()

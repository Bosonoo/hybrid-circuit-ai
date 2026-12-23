"""Public CAESURA audit. No model, training files or hidden labels needed."""
import csv
from collections import defaultdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def load(k):
    files=sorted(ROOT.glob(f"caesura_{k}_[0-9][0-9].csv"))
    out=[]
    for i,file in enumerate(files,1):
        assert file.name.endswith(f"_{i:02d}.csv")
        with file.open(encoding="utf8",newline="")as f:
            rows=[{k:(int(v)if v.removeprefix('-').isdigit()and len(v)<10 else v)for k,v in x.items()}for x in csv.DictReader(f)]
        assert 0<len(rows)<=1900
        out+=rows
    return out


def test():
    assert not sys.flags.optimize
    fits=load("fits")
    steps=load("steps")
    assert fits and len(fits)*1034==len(steps)
    batches=load("receipts")
    data=defaultdict(list,receipts=batches)
    assert len(batches)==sum(24*len(t.TESTS)*len(t.modes(x["arm"]))for x in fits)
    lookup={}
    for z in steps:lookup.setdefault((z["seed"],z["arm"]),[]).append(z)
    for i in (1,2,3):
        fit={r["arm"]:r for r in fits if r["seed"]==i}
        if not fit:continue
        assert len({z["held"]for z in fit.values()})==1
        assert len({z["deck"]for z in fit.values()})==1
        assert len({r["initial"]for a,r in fit.items()if not a.endswith("gru")})<=1
        for a,r in fit.items():
            assert a in t.ALL and r["reused"]==int(a.startswith("original_"))
            if not r["reused"]:assert r["marks"]>0 and float(r["prior"])<.0001
            assert r["sequences"]==16384 and r["words"]>0
            assert float(r["maxdiff"])<.001 and r["matched"]==r["labels"]==r["blind"]==1
            ordinary=a.removeprefix("original_")
            if ordinary=="gru":assert (r["state"],r["params"])==(36,15660 if r["reused"]else 15708)
            else:assert (r["state"],r["params"])==((1393 if r["reused"]else 1397),15559)
            runs=lookup[i,a]
            assert [z["n"]for z in runs]==list(range(1,111))+list(range(101,1025))
            assert sum(z["repeated"]for z in runs)==10
            trace=lambda x:[(z["n"],z["loss"],z["norm"],z["job"],z["item"],z["signal"])for z in x]
            assert trace(runs[100:110])==trace(runs[110:120])
            assert runs[0]["loss"]==r["first"]and runs[-1]["loss"]==r["last"]
        t.summarize(data,i,list(fit))
    for k in ("panels","contrasts","decision"):assert data[k]==load(k),k
    print("CAESURA",len(fits),"fits including",sum(x["reused"]for x in fits),"refits avoided",
          len(batches)*16,"responses including interventions",
          sum(r["passed"]for r in data["decision"]),"passes",sum(r["comparison"]for r in data["decision"]),"leads")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()

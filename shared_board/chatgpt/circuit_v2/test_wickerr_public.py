"""Public WICKERR audit. No model, training files or hidden labels needed."""
import csv
from collections import defaultdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickerr_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def load(k):
    files=sorted(ROOT.glob(f"wickerr_{k}_[0-9][0-9].csv"))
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
    assert len(batches)==sum(168*(1 if x["arm"]=="gru"else 5)for x in fits)
    lookup={}
    for z in steps:lookup.setdefault((z["seed"],z["course"],z["arm"]),[]).append(z)
    for i in (1,2,3):
        fit={(r["course"],r["arm"]):r for r in fits if r["seed"]==i}
        if not fit:continue
        assert len({z["held"]for z in fit.values()})==1
        for c in t.COURSE:
            assert len({z["deck"]for (course,_),z in fit.items()if course==c})<=1
        for a in ("links","gru"):
            assert len({z["initial"]for (_,arm),z in fit.items()if (arm=="gru")== (a=="gru")})<=1
        for (c,a),r in fit.items():
            assert r["reused"]==int(c=="fixed"and a in ("links","pool","gru"))
            assert a in t.ARMS and r["sequences"]==16384 and r["words"]>0
            assert float(r["maxdiff"])<.001 and r["matched"]==r["labels"]==r["blind"]==1
            assert (r["state"],r["params"])==((36,15660)if a=="gru"else(1393,15559))
            runs=lookup[i,c,a]
            assert [z["n"]for z in runs]==list(range(1,111))+list(range(101,1025))
            assert sum(z["repeated"]for z in runs)==10
            trace=lambda x:[(z["n"],z["loss"],z["norm"],z["job"],z["item"],z["signal"])for z in x]
            assert trace(runs[100:110])==trace(runs[110:120])
            assert runs[0]["loss"]==r["first"]and runs[-1]["loss"]==r["last"]
        t.summarize(data,i,list(fit))
    for k in ("panels","contrasts","decision"):assert data[k]==load(k),k
    print("WICKERR",len(fits),"fits including",sum(x["reused"]for x in fits),"refits avoided",
          len(batches)*16,"responses including interventions",
          sum(r["passed"]for r in data["decision"]),"passes",sum(r["comparison"]for r in data["decision"]),"leads")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()

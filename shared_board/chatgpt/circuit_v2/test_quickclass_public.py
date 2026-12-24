"""Independent QUICKCLASS timing and parity checks without local training data."""
import csv
import sys
import math
import statistics
from collections import defaultdict
from pathlib import Path

M=Path(__file__).resolve().parent/"metrics"


def tables():
    t=defaultdict(list)
    for name in ["trials","ticks","blocks"]:
        for path in sorted(M.glob(f"quickclass_{name}_*.csv")):
            with path.open(encoding="utf8",newline="")as f:
                for r in csv.DictReader(f):t[name].append(r)
    return t


def verify(t):
    tests={}
    ticks=defaultdict(list)
    keys=lambda r:(int(r["seed"]),r["mode"],int(r["rank"]))
    for u in t["ticks"]:ticks[keys(u)].append((int(u["step"]),float(u["seconds"])))
    for r in t["trials"]:
        key=keys(r)
        assert key not in tests and 1<=key[0]<=3 and key[1]in("check","end")
        tests[key]=r
        n=64 if key[1]=="check"else 900
        assert [j for j,_ in ticks[key]]==list(range(101,101+n))
        seconds=[v for _,v in ticks[key]]
        assert all(0<x<300 for x in seconds)
        hot=seconds[10:]
        for k,op in [("median",statistics.median),("mean",statistics.mean),
                     ("warm",math.fsum),("sd",statistics.pstdev)]:
            assert math.isclose(float(r[k]),op(hot))
        assert int(r["calls"])==n*int(r["graph"])
        assert int(r["peak"])<6.5*2**30 and int(r["degrees"])<86
        for tag in ("base","goal","config","hash","engine","state"):assert len(r[tag])==64
    assert ticks.keys()==tests.keys()
    gains=[]
    for i in (1,2,3):
        a,b=sorted([tests[i,"check",k]for k in (0,1)],key=lambda x:int(x["graph"]))
        assert int(a["graph"])==0 and int(b["graph"])==1
        assert int(b["rank"])==int(i!=2) and a["state"]==b["state"]and a["hash"]==b["hash"]
        gain=1.-float(b["median"])/float(a["median"])
        gains.append(gain)
        for z in (a,b):assert math.isclose(gain,float(z["saving"]))
        if (i,"end",0) in tests:
            r=tests[i,"end",0]
            assert int(r["graph"])==1 and all(a[k]==r[k]for k in ("base","goal","engine","config"))
            assert (i,"end",1)not in tests
    assert statistics.median(gains)>=.1 and min(gains)>0
    for row in t["blocks"]:
        assert len(tests)==9
        assert int(row["peak"])<86 and float(row["paused"])>=0
        assert int(row["end"])>int(row["start"]) and int(row["updates"])<=1000
        assert row["engine"]==tests[1,"end",0]["engine"]
        assert float(row["compiled"])>=0
    return len(tests),len(t["ticks"]),len(t["blocks"])


if __name__=="__main__":
    assert not sys.flags.optimize
    data=tables()
    print("QUICKCLASS",verify(data))
    proofs={}
    for path in sorted(M.glob("education_blocks_*.csv")):
        with path.open(encoding="utf8",newline="")as f:
            for r in csv.DictReader(f):proofs[r["receipt"]]=r
    for r in data["trials"]:
        if r["mode"]=="end":assert proofs[r["goal"]]["state"]==r["state"]
    for r in data["blocks"]:
        z=proofs[r["record"]]
        assert (r["seed"],r["source"],r["step"])==(z["seed"],z["arm"],z["step"])

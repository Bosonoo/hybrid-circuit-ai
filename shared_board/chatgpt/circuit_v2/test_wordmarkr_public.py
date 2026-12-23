"""Public WORDMARKR recount. Recheck both frozen parents and every transfer."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_twoends_public as before
import wordmarkr_cases as c
import wordmarkr_totals as t
import csv
import test_wordmark_public as repeat


def load(label):
    files=sorted(before.prior.ROOT.glob("wordmarkr_"+label+"_[0-9][0-9].csv"))
    for j,p in enumerate(files,1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8",newline="")as f:
            rows=[{k:int(v)if v.removeprefix("-").isdigit()and len(v)<10 else v for k,v in row.items()}for row in csv.DictReader(f)]
        assert 1<=len(rows)<=900
        yield from rows


def test():
    assert not sys.flags.optimize
    groups=c.decks()
    assert len(groups)==31 and all(len(rows)==24 for rows in groups.values())
    t0=defaultdict(list)
    t0["records"]=list(load("records"))
    par={(k["seed"],k["mode"]):k for k in repeat.load("runs")}
    exact={(r["seed"],r["mode"],r["panel"],r["j"]):r["answers"].split("|")[0]
         for r in repeat.load("records")if r["mode"]in ("gru","next")}
    runs=list(load("runs"))
    seeds=sorted({r["seed"]for r in runs})
    assert len(t0["records"])==len(runs)*24*len(groups)
    assert len(runs)==len(seeds)*len(c.ARMS)
    for i in seeds:
        assert i in (1,2,3)and {z["mode"]for z in runs if z["seed"]==i}==set(c.ARMS)
        for z in runs:
            if z["seed"]!=i:continue
            prev=par[i,"gru"if z["mode"]=="gru"else "next"]
            assert all(z[k]==prev[k]for k in ("model","state","params"))
            assert z["source"]==prev["finish"]and len(z["exam"])==len(z["replay"])==64
            assert all(math.isfinite(float(z[k]))and float(z[k])>0 for k in ("runtime","seconds","checked","again"))
        t.assemble(t0,i)
    for z in t0["records"]:
        if z["panel"]in c.c.ALL and z["mode"]in ("gru","first"):
            mode="gru"if z["mode"]=="gru"else"next"
            assert z["output"]==exact[z["seed"],mode,z["panel"],z["j"]]
        assert len(z["item"])==64
    for key in ("panels","pairs","retention","contrast","decision"):
        assert t0[key]==list(load(key)),key
    print("WORDMARKR",len(runs),len(t0["records"]),t0["decision"])


if __name__=="__main__":test()

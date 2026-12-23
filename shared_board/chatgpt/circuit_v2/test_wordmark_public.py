"""Public WORDMARK recount. Recheck both frozen parents and every transfer."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_twoends_public as before
import wordmark_cases as c
import wordmark_totals as t
import csv
import test_twoendsr_public as repeat


def load(label):
    files=sorted(before.prior.ROOT.glob("wordmark_"+label+"_[0-9][0-9].csv"))
    for j,p in enumerate(files,1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8",newline="")as f:
            rows=[{k:int(v)if v.removeprefix("-").isdigit()and len(v)<10 else v for k,v in row.items()}for row in csv.DictReader(f)]
        assert 1<=len(rows)<=900
        yield from rows


def test():
    assert not sys.flags.optimize
    runs=list(load("runs"))
    data=defaultdict(list,records=list(load("records")))
    steps=defaultdict(list)
    for x in load("steps"):
        assert all(math.isfinite(float(x[k]))and float(x[k])>=0 for k in ("loss","norm"))
        assert all(0<=x[k]<=16 for k in ("job","tool","effect"))
        steps[x["seed"],x["mode"]].append(x)
    if not runs:
        assert not steps and not data["records"]
        print("WORDMARK pending")
        return
    seeds=sorted({x["seed"]for x in runs})
    assert set(seeds)<={1,2,3}
    assert len(set(x["scripts"]for x in runs))==len(set(x["decks"]for x in runs))==len(set(x["condition"]for x in runs))==1
    assert len(steps)==len(c.ARMS)*len(seeds)
    assert len(runs)==len(t.STUDY)*len(seeds)
    previous={(x["seed"],x["mode"]):x for x in before.load("runs")}
    frozen={(x["seed"],x["mode"],x["panel"],x["j"]):x for x in before.load("records")if x["mode"]in c.BASE}
    matched={(x["seed"],x["mode"],x["panel"],x["j"]):x for x in repeat.load("records")
             if x["mode"]in ("turn","gru")}
    assert len(matched)==3*2*len(c.earlier.ALL)*24
    frozen.update(matched)
    gates=[(x["seed"],x["gain"])for x in before.load("changes")if x["panel"]=="passive"]
    assert len(gates)==3 and min(n for _,n in gates)>=40
    assert max(r["transfers"]for r in before.load("decision"))<48
    for i in seeds:
        assert {x["mode"]for x in runs if x["seed"]==i}==set(t.STUDY)
        course=c.stamp(list(c.teaching(i)))
        for x in runs:
            if x["seed"]!=i:continue
            a=x["mode"]
            ref=previous[i,a if a in c.BASE or a=="gru"else "both"]
            assert x["course"]==course and x["parent"]==ref["author"]
            assert x["state"]==ref["state"] and float(x["maxdiff"])<.001
            assert x["params"]==ref["params"]+(386 if a in t.LEARN else 0)
            assert all(len(x[k])==64 for k in ("scripts","decks","setup","condition","finish","exam","replay","model","initial"))
            if a in c.BASE:
                assert x["initial"]==x["model"]==x["parent"] and x["trainable"]==0 and x["finish"]==ref["replay"]
                continue
            assert x["initial"]!=x["model"]and all(len(x[k])==64 for k in ("pre","restart","weight"))
            assert x["trainable"]==(x["params"]if a=="gru"else 386)
            leg=steps[i,a]
            assert [(r["leg"],r["step"])for r in leg]==[(0,j)for j in range(1,111)]+[(1,j)for j in range(101,c.STEPS+1)]
            assert [dict(r,leg=1)for r in leg[100:110]]==leg[110:120]
        t.assemble(data,i)
    for r in data["records"]:
        k=r["seed"],r["mode"],r["panel"],r["j"]
        if k in frozen:assert all(r[v]==frozen[k][v]for v in ("answers","proof"))
        assert len(r["proof"])==64 and 0<=float(r["delta"])<.001
        assert bool(r["alternative"])==(r["mode"]in t.LEARN and r["panel"]in t.SWAPS)
        assert len(r["exchanged"])==(64 if r["alternative"]else 0)
        assert 0<=float(r["gain"])<=2
    for name in ("panels","repaired","pairs","contrast","decision"):
        assert data[name]==list(load(name)),name
    print("WORDMARK",len(runs),len(data["records"]),data["decision"])


if __name__=="__main__":test()

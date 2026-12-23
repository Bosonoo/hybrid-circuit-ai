"""No weights needed. Reconstruct the registered TWOENDS screens and baseline answers."""
from pathlib import Path
from collections import defaultdict
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_caesura_public as prior
import twoends_totals as t
import twoends_cases as c


def load(label):
    files=sorted(prior.ROOT.glob("twoends_"+label+"_[0-9][0-9].csv"))
    rows=[]
    for j,p in enumerate(files,1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8",newline="")as f:
            values=[{k:int(v)if v.removeprefix("-").isdigit()and len(v)<10 else v for k,v in r.items()}for r in csv.DictReader(f)]
        assert 1<=len(values)<=1100
        rows.extend(values)
    return rows


def test():
    assert not sys.flags.optimize
    runs=load("runs")
    data=defaultdict(list,records=load("records"))
    if not runs:
        assert not data["records"]
        print("TWOENDS pending")
        return
    relevant={"normal":"both","pooled":"pooled","gru":"gru"}
    baselines={(x["seed"],x["arm"],x["panel"],x["j"],x["mode"]):x for x in prior.load("receipts")
               if x["arm"]in relevant.values()}
    fits={(x["seed"],x["arm"]):x for x in prior.load("fits")}
    seeds=sorted(set(r["seed"]for r in runs))
    assert set(seeds)<={1,2,3}and len(runs)==len(seeds)*len(c.MODES)
    assert len(set(r["scripts"]for r in runs))==1
    decks=c.stamp({p:c.stamp(list(c.held(p)))for p in c.ALL})
    for r in runs:
        arm=relevant.get(r["mode"],"both")
        earlier=fits[r["seed"],arm]
        assert r["source"]==arm and r["base"]==earlier["replay"]
        assert all(r[k]==earlier[k]for k in ("author","params","state","fit"))
        assert r["decks"]==decks and float(r["worst"])<.001
    assert len(data["records"])==len(runs)*24*len(c.ALL)
    for r in data["records"]:
        assert len(r["proof"])==64 and 0<=float(r["diff"])<.001
        if r["mode"]in relevant and r["panel"]in c.prior.TESTS:
            for op,row in t.unpack(r):
                old=baselines[r["seed"],relevant[r["mode"]],r["panel"],r["j"],op]
                assert old["choices"]==row["choices"]and old["ties"]==row["ties"]
    for i in seeds:
        assert set(r["mode"]for r in runs if r["seed"]==i)==set(c.MODES)
        t.summarize(data,i)
    for name in ("panels","paired","changes","decision"):assert data[name]==load(name),name
    print("TWOENDS",len(runs),len(data["records"]),data["decision"])


if __name__=="__main__":test()

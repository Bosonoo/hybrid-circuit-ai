"""Read-only replay of all LASTSAY conclusions from anonymised decisions."""
import csv
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lastsay_totals import ARMS,tally


def load(key):
    data=[]
    for j,p in enumerate(sorted((Path(__file__).resolve().parent/"metrics").glob("lastsay_"+key+"_*.csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            rows=[{k:int(v)if len(v)<=10 and v.lstrip("-").isdigit()else v for k,v in r.items()}
                     for r in csv.DictReader(f)]
        assert 1<=len(rows)<=1200
        data.extend(rows)
    return data


def main():
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    trials=load("study")
    t=defaultdict(list)
    t["cases"]=load("cases")
    runs=load("runs")
    steps=load("steps")
    assert len(runs)==6*len(trials)and len(steps)==5*512*len(trials)
    for v in trials:
        i=v["seed"]
        assert v["count"]==137507 and v["batch"]==64 and v["steps"]==512 and i in (1,2,3)
        local={r["arm"]:r for r in runs if r["seed"]==i}
        assert set(local)==set(ARMS)
        assert len({r["truth"]for r in local.values()})==len({r["shuffle"]for r in local.values()})==1
        assert all(local[k]["inputs"]==local["word"]["inputs"]for k in ("bag","gru"))
        assert local["paired"]["inputs"]==local["piece"]["inputs"]
        for arm,r in local.items():
            assert r["effective"]==137507-32*(4096-r["active"])
            assert (r["trained"]==r["initial"])==(arm=="paired")
            assert float(r["error"])<=1e-4
            ids=[z["j"]for z in steps if z["seed"]==i and z["arm"]==arm]
            assert ids==list(range(0 if arm=="paired"else 512))
        allrows=[r for r in t["cases"]if r["seed"]==i]
        assert [r["j"]for r in allrows]==list(range(3740))
        new=[r for r in allrows if r["block"]=="new"]
        assert len(new)==192 and not any(r["normal"]or r["seen"]for r in new)
        assert all(bool(z["image"])==bool(z["held"])for z in allrows)
        for a,b in zip(new[::2],new[1::2],strict=True):
            assert a["word_input"]!=b["word_input"]and a["word_bag"]==b["word_bag"]
            assert (a["label"],b["label"])==(0,1)
            assert a["bag_hold"]==b["bag_hold"]
        tally(t,i)
    assert t["panels"]==load("panels")and t["status"]==load("status")
    print("LASTSAY",len(trials),"seeds",len(t["cases"]),"cases",sum(r["passed"]for r in t["status"]),"passed")


if __name__=="__main__":main()

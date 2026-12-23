"""Offline counterphrase enumeration. Compare exact bag and unchanged controls."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterphrase_cases as world
import counterphrase_totals as totals
import test_carrytone_public as previous


def read(name):
    rows=[]
    for j,f in enumerate(sorted(previous.TABLE.glob("counterphrase_"+name+"_??.csv")),1):
        assert f.name.endswith("_%02d.csv"%j)
        with f.open("r",encoding="utf8",newline="")as stream:
            block=[{k:previous.value(v)for k,v in row.items()}for row in csv.DictReader(stream)]
        assert 0<len(block)<=1100
        rows.extend(block)
    return rows


def test():
    assert sys.flags.isolated and not sys.flags.optimize
    cases=world.check()
    old={(r["seed"],r["kind"],r["arm"]):r for r in previous.read("proofs")}
    old_pics={(r["seed"],r["row"]):r for r in previous.read("images")}
    old_votes={(r["seed"],r["kind"],r["arm"],r["row"]):r for r in previous.read("votes")}
    t=defaultdict(list)
    for name in ("pictures","studies","proofs","votes"):t[name]=read(name)
    seen=set()
    for z in t["studies"]:
        i=z["seed"]
        assert i in (1,2,3)and i not in seen
        seen.add(i)
        pics=[r for r in t["pictures"]if r["seed"]==i]
        for j,(r,b)in enumerate(zip(pics,cases,strict=True)):
            assert (j,*b[:-1],len(b[-1]))==tuple(r[k]for k in
                    ("row","lead","j","n","span","pos","y","glyphs"))
            if r["again"]>=0:
                assert r["input"]==old_pics[i,r["again"]]["input"]
        labels=set()
        for p in t["proofs"]:
            if p["seed"]!=i:continue
            key=i,p["kind"],p["arm"]
            assert key not in labels
            labels.add(key)
            assert 0<=p["serial"]<1e-4 and 0<=p["compare"]<1e-4
            assert (p["trained"],p["prior"])==(old[key]["trained"],old[key]["record"])
        assert len(labels)==9
        for r in t["votes"]:
            if r["seed"]!=i:continue
            key=i,r["kind"],r["arm"]
            assert key in labels
            truth=1/(1+math.exp(r["answer"]-r["silent"])+math.exp(r["story"]-r["silent"]))
            assert abs(r["stop"]-truth)<1e-5
            prior=pics[r["row"]]["again"]
            if prior>=0:assert abs(old_votes[key+(prior,)]["stop"]-r["stop"])<1e-4
        totals.compute(t,i)
    assert len(t["pictures"])==816*len(seen)and len(t["votes"])==9*len(t["pictures"])
    for name in ("panels","decisions"):assert t[name]==read(name)
    print("COUNTERPHRASE",len(seen),"seeds",len(t["votes"]),"decisions",
               sum(x["order"]for x in t["decisions"]),"valid order tests")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()

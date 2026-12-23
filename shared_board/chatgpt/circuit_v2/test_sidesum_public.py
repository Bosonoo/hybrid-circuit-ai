"""Check the SIDESUM arithmetic and source-match tables without model files."""
from pathlib import Path
from collections import Counter
import csv
import sys


def items(name):
    d=Path(__file__).resolve().parent/"metrics"
    for file in sorted(d.glob("sidesum_"+name+"_*.csv")):
        with file.open(encoding="utf8")as f:yield from csv.DictReader(f)


def key(z):return z["actor"],z["seed"]


def check():
    fits=list(items("fits"))
    panels=list(items("panels"))
    runs=list(items("runs"))
    rows=list(items("rows"))
    assert len(fits)==len(set(map(key,fits)))>0
    assert len(runs)==45*len(fits) and len(rows)==540*len(fits)and len(panels)==7*len(fits)
    for z in fits:
        mine=lambda v:[q for q in v if key(q)==key(z)]
        table=mine(rows)
        groups=mine(panels)
        paths=mine(runs)
        assert len(table)==540 and len(groups)==7 and len(paths)==45
        passed={}
        for x in groups:
            group=x["group"]
            obs=[q for q in table if q["group"]==group]
            assert len(obs)==int(x["n"])==dict(first=96,both=384).get(group,12)
            counts=Counter(q["reply"]for q in obs)
            assert len(counts)==int(x["different"]) and max(counts.values())==int(x["mode"])
            for k in ("word","digit","mention","blank","ended","invalid"):
                assert sum(int(q[k])for q in obs)==int(x[k])
            passed[group]=int(x["word"])
        for q in table:
            assert int(q["word"])<=int(q["ended"])and int(q["digit"])<=int(q["ended"])
            for c in ("upper","lower","space"):
                assert 1<=int(q[c+"_rank"])<=4096 and 0<=float(q[c+"_prob"])<=1
        assert {p["group"]for p in paths}==set(passed)
        verified=sum(p["previous"]=="1" for p in paths)
        assert int(z["verified"])==verified
        [first]=[q for q in table if q["group"]=="plain"and q["j"]=="0"]
        assert first["word"]==z["clean"]and passed["both"]==int(z["double"])and passed["first"]==int(z["first"])
        assert all(v["reply"]==first["reply"]for v in table if v["group"]=="reset")
        ok=z["clean"]=="1"and min(passed[g]for g in ("plain","add","symbol"))>=10 and passed["both"]>=377
        assert int(z["passed"])==int(ok and int(z["archived"])==1 and verified==32)
    print("SIDESUM",len(fits),"fits",len(rows),"answers",sum(int(z["passed"])for z in fits),"passes")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    check()

"""RELAYTRACE public replay, no weights required."""
from pathlib import Path
import sys
import csv
from fractions import Fraction
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytrace_scores as s


def check():
    assert not sys.flags.optimize
    metrics=Path(__file__).resolve().parent/"metrics"
    tables=s.all_panels()
    for name in ("allocation","curve","decision"):
        data=[]
        for path in sorted(metrics.glob("relaytrace_"+name+"_*.csv")):
            with path.open(encoding="utf-8-sig",newline="")as f:data.extend(csv.DictReader(f))
        assert [{k:str(v)for k,v in r.items()}for r in tables[name]]==data,name
    baseline=defaultdict(dict)
    for r in s.rows("panels"):
        if r["mode"]in ("timed","gru"):
            baseline[s.key(r)][r["panel"]]=r
    for z in tables["allocation"]:
        if z["kind"]!="all":continue
        r=baseline[s.key(z)][z["panel"]]
        assert z["learned"]==r["correct"] and z["n"]==r["n"] and z["passes"]==r["passes"]
        assert z["learned_groups"]==r["complete"]
        assert z["ever"]+z["missing"]==z["n"]
        if not z["changes_from_mode"]:
            assert Fraction(z["within_num"],z["within_den"])==z["learned"]
        if not z["rule_changes"]:assert z["rule"]==z["learned"]
    last={}
    for z in tables["curve"]:
        k=s.key(z),z["panel"],z["kind"]
        if z["depth"]>1:
            assert last[k]+z["repaired"]-z["spoiled"]==z["correct"]
            assert z["stuck"]<=z["unchanged"]<=z["n"]-z["repaired"]-z["spoiled"]
        last[k]=z["correct"]
    print("RELAYTRACE",len(tables["decision"]),"fits",sum(v["complete"]for v in tables["decision"]),"passed")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()

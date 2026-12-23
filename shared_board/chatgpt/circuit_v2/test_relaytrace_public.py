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
    chosen={(s.key(t),t["idx"],t["step"]):t["ok"]for t in s.rows("read")}
    splits=defaultdict(lambda:defaultdict(list))
    for t in s.rows("items"):
        if t["panel"]in ("common","novel"):
            k=s.key(t)
            step=1 if k[0]=="bareequalres" else t["timed"]
            splits[k][t["panel"],t["block"]].append(chosen[k,t["idx"],step])
    for z in tables["allocation"]:
        if z["kind"]!="all":continue
        r=baseline[s.key(z)][z["panel"]]
        assert z["learned"]==r["correct"] and z["n"]==r["n"] and z["passes"]==r["passes"]
        if z["panel"]=="joint":
            # The allocation table keeps the two wordings separate. The
            # original table requires the same block to pass both at once.
            parts=splits[s.key(z)]
            assert len(parts)==z["groups"]==48 and all(len(b)==12 for b in parts.values())
            wins=[{idx for (panel,idx),bits in parts.items()if panel==name and all(bits)}
                  for name in ("common","novel")]
            assert z["learned_groups"]==sum(map(len,wins))
            assert r["groups"]==24 and r["complete"]==len(wins[0]&wins[1])
        else:assert z["learned_groups"]==r["complete"]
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

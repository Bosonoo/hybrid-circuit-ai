"""Recompute FERRULE gates and paired effects from public outcomes alone."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ferrule_totals as g

ROOT=Path(__file__).resolve().parent/"metrics"


def integer(v):
    return int(v)if re.fullmatch("-?[0-9]{1,9}",v)else v


def load(name):
    paths=sorted(ROOT.glob("ferrule_"+name+"_[0-9][0-9].csv"))
    tables=[]
    for k,p in enumerate(paths,1):
        assert p.name.endswith("_%02d.csv"%k)
        with p.open("r",encoding="utf8",newline="")as f:
            rows=[{key:integer(val)for key,val in r.items()if val!=""}for r in csv.DictReader(f)]
        assert 0<len(rows)<=500
        tables.extend(rows)
    return tables


def test():
    assert not sys.flags.optimize
    exams=load("exam")
    t=defaultdict(list,branches=load("branches"))
    assert len(t["branches"])==768*len(exams)
    assert len(load("blocks"))==12*len(exams)
    pairs=load("paired")
    for trial in exams:
        seed=trial["seed"]
        marks=[z for z in pairs if z["seed"]==seed]
        assert len(marks)==trial["gpu"]*512
        assert all(z["same"]==int(z["original"]==z["new"])<=z["outputs"]for z in marks)
        g.count(t,seed)
    for k in ("panels","change","decision"):assert t[k]==load(k),k
    print("FERRULE",len(exams),len(t["branches"]),t["decision"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    test()

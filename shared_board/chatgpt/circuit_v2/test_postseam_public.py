"""Reconstruct POSTSEAM scores from the public receipts alone."""
from pathlib import Path
from collections import defaultdict
import re
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from postseam_totals import recount


def table(name):
    p=Path(__file__).resolve().parent/"metrics"/("postseam_"+name+".csv")
    if not p.exists():return []
    with p.open(encoding="utf-8-sig",newline="")as f:
        return [{k:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for k,v in r.items()}for r in csv.DictReader(f)]


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("history","answers","tests"):t[k]=table(k)
    registered={(r["seed"],r["panel"])for r in t["tests"]}
    assert sorted(registered)==sorted({(r["seed"],r["panel"])for r in t["history"]})
    assert len(registered)==len(t["tests"])==len(t["history"])//4
    verified=set()
    for k in sorted(registered):
        assert k[0]in (1,2,3)and k[1]in ("repeat","further")
        cases=[r for r in t["history"]if (r["seed"],r["panel"])==k]
        assert sorted(r["j"]for r in cases)==list(range(4,8))
        for r in cases:
            assert 0<=r["gold"]<131 and 0<=r["other"]<131 and r["gold"]!=r["other"]
            assert r["actual"]==int(r["j"]%2==0)
            assert all(0<=float(r[z])<=1 for z in ("open","first_write","edit_write","ask_write"))
        verified.add(k[0])
    for i in sorted(verified):recount(t,i)
    for k in ("totals","decision"):assert t[k]==table(k)
    print("POSTSEAM",len(registered),"panels",len(t["answers"]),"alternative proposals")


if __name__=="__main__":check()

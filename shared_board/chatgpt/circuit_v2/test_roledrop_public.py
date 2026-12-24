"""Recount signed role readings and joins to available verified stories."""
from collections import defaultdict
from pathlib import Path
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from roledrop_totals import roll,ROLES


def get(x):
    return list(table("roledrop",x))


def key(q):return q["seed"],q["arm"]


def digest(z):
    assert re.fullmatch("[0-9a-f]{64}",str(z))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    t["items"]=get("items")
    fits=get("fits")
    assert len(fits)==12 and len(get("runs"))==3
    confirmed={key(q):q["bundle"]for q in get("authors")}
    for spec in fits:
        assert bool(spec["matching"])==(key(spec)in confirmed)
        if spec["matching"]:assert spec["bundle"]==confirmed[key(spec)]
    assert len(t["items"])==31104 and len(get("marks"))==240
    assert len(get("activity"))==2880
    for a in get("activity"):
        assert 0<=float(a["permission"])<=1 and float(a["delta"])>=0 and float(a["motion"])>=0
    labels={}
    for q in t["items"]:
        digest(q["probe"])
        assert q["kind"]in ROLES and q["form"]in ("common","far","return")
        assert q["correct"]==int(q["first"]==q["want"])and q["want"]!=q["rival"]
        assert q["no_blank"]==int(q["word"]==q["want"])and q["paired"]==int(float(q["margin"])>1.e-8)
        assert q["empty"]==int(q["first"]==131)and q["other"]==int(q["first"]==q["rival"])
        assert q["rank"]in range(1,133)and 0<=float(q["prob"])<=1 and 0<=float(q["abstain"])<=1
        assert q["available"]==int(key(q)in confirmed)
        assert q["used"]+q["ignored"]==q["correct"]*q["available"]
        assert q["used"]+q["rescued"]==q["spoken"]
        assert not q["spoken"]or q["available"]
        k=q["form"],q["j"],q["d"],q["kind"]
        assert labels.setdefault(k,(q["want"],q["rival"]))==(q["want"],q["rival"])
        if q["available"]:digest(q["draft"])
        assert math.isfinite(float(q["margin"]))
    roll(t)
    for x in ("panels","change"):assert t[x]==get(x)
    print("ROLEDROP",len(t["items"]),"positions",len(confirmed),"matched author runs")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()

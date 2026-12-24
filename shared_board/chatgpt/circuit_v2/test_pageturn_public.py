"""Verify PAGETURN and all completed interventions with public scores only."""
from pathlib import Path
import sys
import re
from collections import defaultdict
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pageturn_totals import compare,outcome
from test_pagekeep_public import table as parent


def number(v):
    if re.fullmatch("-?[0-9]{1,10}",v):return int(v)
    if re.fullmatch("-?[0-9]+(?:[.][0-9]*)?(?:e[+-]?[0-9]+)?",v)and len(v)<32:return float(v)
    return v


def table(k):
    for f in sorted((Path(__file__).resolve().parent/"metrics").glob("pageturn_"+k+"_*.csv")):
        with f.open(encoding="utf8",newline="")as stream:
            for row in csv.DictReader(stream):
                yield {j:number(v)for j,v in row.items()}


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    b={v["seed"]:v for v in table("bundles")}
    earlier={v["seed"]:v for v in parent("bundles")}
    past=[v for v in parent("turns")if v["arm"]=="keep"]
    for i,z in b.items():
        assert i in (1,2,3)and z["parent"]==earlier[i]["policy"]
        assert z["writer"]==53194990 and z["selector"]==15580 and z["position"]==5632
        assert z["added_state"]==664 and z["activity"]==30015 and z["retained"]==657
        assert all(re.fullmatch("[a-f0-9]{64}",z[k])for k in ("seal","method","policy","prior","checked"))
    for k in ("turns","visits","decision"):t[k]=list(table(k))
    seen=set()
    for x in t["decision"]:
        i,g,a=x["seed"],x["panel"],x["arm"]
        assert i in b and g in ("repeat","further")and a in ("scan","shut")
        assert (i,g,a)not in seen and x["policy"]==b[i]["policy"]
        seen.add((i,g,a))
        take=lambda k:[v for v in t[k]if(v["seed"],v["panel"],v["arm"])==(i,g,a)]
        visits,turns=take("visits"),take("turns")
        assert len(visits)==20 and len(turns)==80
        for j,v in enumerate(visits):
            z=turns[4*j:4*j+4]
            assert all(q["case"]==j and q["turn"]==k for k,q in enumerate(z))
            assert all(re.fullmatch("[a-f0-9]{64}",v[k])for k in ("snapshot","archive","last","resumed"))
            assert v["passed"]==int(all(q["passed"]for q in z))
            if j>=16:assert v["snapshot"]==visits[j-4]["snapshot"]
        for r in turns:
            assert 0<=r["size"]<=224
            if r["word"]<0:assert r["eye_intent"]==-1
            else:
                mode=r["eye_intent"]
                assert mode in (0,1,2) and 0<=r["eye_risk"]<=1
                if mode==2 and r["eye_risk"]<.2:mode=0
                assert mode==r["eye_mode"]and r["eye_offered"]==int(a=="scan"and mode==2)
                assert r["eye_offered"]or not r["eye_visible"]
        q=turns[:64]
        assert sum(v["passed"]for v in visits[:16])==x["good"]
        assert sum(r["right"]*r["delivery"]for r in q if r["request"]and r["slot"]!="story")==x["short"]
        assert sum(r["passed"]for r in q if r["slot"]=="chosen")==x["own"]
        assert sum(r["passed"]for r in q if r["slot"]=="story")==x["whole"]
        assert sum(r["delivery"]for r in q if r["request"])==x["delivered"]
        assert sum(r["effect"]for r in turns)==x["applied"]and sum(r["raw"]for r in turns)==x["proposed"]
        gate=x["good"]>=13 and min(x[k]for k in ("story","update","rest","contact","whole","own"))>=3
        gate=gate and 10*x["short"]>=9*x["n"]and 10*x["delivered"]>=9*x["requests"]
        gate=gate and not x["applied"]and not x["proposed"]and sum(r["passed"]for r in turns if r["slot"]=="go")==4
        assert int(gate)==x["passed"]
    assert len(t["turns"])==len(seen)*80 and len(t["visits"])==len(seen)*20
    for i in sorted(b):
        for g in ("repeat","further"):
            compare(t,i,g,[v for v in past if(v["seed"],v["panel"])==(i,g)])
        outcome(t,i)
    for k in ("paired","effect"):assert t[k]==list(table(k)),k
    print("PAGETURN",len(b),"bundles",len(seen),"panels",len(t["paired"]),"matches",t["effect"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()

"""Recompute MARBLING gates and paired effects from public outcomes alone."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marbling_totals as g

ROOT=Path(__file__).resolve().parent/"metrics"


def integer(v):
    return int(v)if re.fullmatch("-?[0-9]{1,9}",v)else v


def load(name):
    paths=sorted(ROOT.glob("marbling_"+name+"_[0-9][0-9].csv"))
    tables=[]
    for k,p in enumerate(paths,1):
        assert p.name.endswith("_%02d.csv"%k)
        with p.open("r",encoding="utf8",newline="")as f:
            rows=[{key:integer(val)for key,val in r.items()if val!=""}for r in csv.DictReader(f)]
        assert 0<len(rows)<=600
        tables.extend(rows)
    return tables


def test():
    assert not sys.flags.optimize
    base=("items","open","old")
    count=("panels","retained","outside","decision","compare")
    t=defaultdict(list,{k:load(k)for k in base})
    exams=load("exam")
    with (ROOT/"marbling_local.csv").open("r",encoding="utf8",newline="")as f:small=list(csv.DictReader(f))
    assert len(small)==3 and {z["arm"]for z in small}==set(g.ARMS[1:])
    assert len({z["new"]for z in small})==3 and len({z["initial"]for z in small})==1
    assert all(float(z["serial"])<1.e-5 for z in small)
    if not exams:
        print("MARBLING 3 local tests only")
        return
    obs=load("proofs")
    assert len(obs)==11*len(exams)
    assert len(t["items"])==len(t["old"])==96*len(exams)
    assert len(t["open"])==12*len(exams)
    for z in t["items"]:
        assert z["copied"]<=z["lines"]and z["shared"]<=z["span"]
        assert z["callback"]==int(z["one"]and 0<=z["intro"]<z["cue"]<z["last"]and 3*z["last"]>=2*z["words"])
        assert z["recall"]==z["name_answer"]*z["item_answer"]
        assert z["action"]==z["tool"]*int(z["detector"]==1)
    steps=load("steps")
    fits=load("fits")
    assert len(steps)==1034*len(fits)and len(fits)==sum(e["arm"]!="original"for e in exams)
    for fit in fits:
        a,i=fit["arm"],fit["seed"]
        assert fit["count"]==1024 and fit["params"]==5071147 and fit["batch"]==8
        z=[v for v in steps if v["seed"]==i and v["arm"]==a]
        assert len(z)==1034
        for m,n in ((0,range(1,75)),(1,range(65,1025))):
            assert [v["n"]for v in z if v["leg"]==m]==list(n)
        project=lambda r:{k:v for k,v in r.items()if k not in ("leg","repeat","seconds")}
        assert list(map(project,z[64:74]))==list(map(project,z[74:84]))
        assert sum(x["repeat"]for x in z)==10 and float(z[0]["read"])>0
        assert float(fit["weight"])==(0. if a=="plain"else .25)
        assert float(z[0]["teacher"])>0 and float(z[0]["here"])==float(z[0]["there"])==0.
        assert all(float(z[1][k])>0 for k in ("deposit","interpret","use","read","teacher","here","there"))
        assert all(q["targets"]==88 and q["calls"]==27 for q in z)
        assert z[0]["text"]==fit["first"] and z[-1]["text"]==fit["last"]
    for e in exams:
        assert e["state"]==28453 and len(e["matches"])==12 and e["same"]==e["matches"].count("1")
        a=e["arm"]
        i=e["seed"]
        source=[x for x in obs if x["seed"]==i and x["arm"]==a]
        assert len(source)==11 and sum(k["form"]=="far"for k in source)==4
    clock=load("clock")
    for row in clock:
        matches=[e for e in exams if e["seed"]==row["seed"] and e["arm"]==row["arm"]]
        assert len(matches)==1
        assert len(row["return_hash"])==64 and (int(row["size"])>0)==(row["phase"]=="replay")
    for e in exams:
        times=[row for row in clock if row["seed"]==e["seed"]and row["arm"]==e["arm"]]
        if times:
            assert [r["phase"]for r in times]==([] if e["arm"]=="original" else ["pre","fit"])+["exam","replay"]
            assert len({r["return_hash"]for r in times})==1
    sources=load("sources")
    assert sum(s["arms"]for s in sources)==len(exams)
    for s in sources:
        i=s["seed"]
        assert 1<=i<=3 and s["reserved"]>0 and s["maximum"]<=768
        arms=[e["arm"]for e in exams if e["seed"]==i]
        assert arms==[k for k in g.ARMS if k in arms] and arms[0]=="original"and len(arms)==s["arms"]
        for a in arms:g.panel(t,i,a)
        g.comparisons(t,i,arms)
    for k in count:assert t[k]==load(k),k
    print("MARBLING",len(exams),"runs",len(t["items"]),"direct stories",
          len(t["open"]),"open",sum(q["promote"]for q in t["decision"]),"promotions")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",action="store_true",required=True)
    parser.parse_args()
    test()

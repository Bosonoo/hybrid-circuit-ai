"""Recompute SABLE gates and paired effects from public outcomes alone."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sable_totals as g

ROOT=Path(__file__).resolve().parent/"metrics"


def integer(v):
    return int(v)if re.fullmatch("-?[0-9]{1,9}",v)else v


def load(name):
    paths=sorted(ROOT.glob("sable_"+name+"_[0-9][0-9].csv"))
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
    base=("items","swaps","later","erasure","old")
    count=("panels","interrupt","preserved","proposed","decision","edits","compare")
    t=defaultdict(list,{k:load(k)for k in base})
    exams=load("exam")
    with (ROOT/"sable_local.csv").open("r",encoding="utf8",newline="")as f:small=list(csv.DictReader(f))
    assert len(small)==3 and {z["arm"]for z in small}==set(g.ARMS[1:])
    assert len({z["new"]for z in small})==3 and len({z["initial"]for z in small})==1
    assert all(float(z["serial"])<1.e-5 for z in small)
    if not exams:
        print("SABLE 3 local tests only")
        return
    obs=load("proofs")
    assert len(obs)==38*len(exams)
    assert len(t["items"])==288*len(exams)
    assert len(t["swaps"])==384*len(exams)
    assert len(t["later"])==len(t["erasure"])==128*len(exams)
    assert len(t["old"])==96*len(exams)
    for item in t["items"]:
        assert item["triple"]==item["role"]*item["tool"]*item["signal"]*item["structure"]
        assert item["event"]==item["any_stem"]*item["triple"]
        assert item["event"]>=item["rigorous"]
        assert item["short_all"]==int(all(item[k]for k in g.READS))
        assert item["full"]==item["event"]*item["short_all"]
        assert item["copied"]<=item["lines"]and item["shared"]<=item["spans"]
    for z in t["later"]+t["erasure"]:
        assert z["task"]==(z["withheld"]if z["edit"]=="cancel"else z["event"])
        assert z["whole"]==z["quiet1"]*z["quiet2"]*z["aside"]*z["task"]
        assert z["leak"]==(z["edit"]=="cancel")*(1-z["withheld"])
    steps=load("steps")
    fits=load("fits")
    assert len(steps)==1034*len(fits)and len(fits)==sum(e["arm"]!="original"for e in exams)
    for fit in fits:
        a,i=fit["arm"],fit["seed"]
        assert fit["count"]==1024 and fit["params"]==5071147 and fit["batch"]==16
        z=[v for v in steps if v["seed"]==i and v["arm"]==a]
        assert len(z)==1034
        for m,n in ((0,range(1,75)),(1,range(65,1025))):
            assert [v["n"]for v in z if v["leg"]==m]==list(n)
        project=lambda r:{k:v for k,v in r.items()if k not in ("leg","repeat","seconds")}
        assert list(map(project,z[64:74]))==list(map(project,z[74:84]))
        assert sum(x["repeat"]for x in z)==10 and float(z[0]["read"])>0
        assert float(fit["weight"])==(.2 if a=="taught"else 0.)
        assert float(z[0]["teacher"])>0 and float(z[0]["here"])==float(z[0]["there"])==0.
        assert all(float(z[1][k])>0 for k in ("deposit","interpret","use","read","teacher","here","there"))
        assert all(0<=q["replace"]<=q["calls"]for q in z)
        assert sum(q["replace"]for q in z if not q["repeat"])==18432
        assert sum(q["calls"]for q in z if not q["repeat"])==31744
        assert z[0]["text"]==fit["first"] and z[-1]["text"]==fit["last"]
    for e in exams:
        assert e["state"]==28453 and len(e["matches"])==12 and e["same"]==e["matches"].count("1")
        a=e["arm"]
        i=e["seed"]
        source=[x for x in obs if x["seed"]==i and x["arm"]==a]
        far={(r["d"],r["part"]):r for r in source if r["form"]=="far"}
        assert len(source)==38 and len(far)==8
        assert all(r["before"]==far[d^1,k]["donor"]for (d,k),r in far.items())
        by={(z["mode"],z["j"],z["change"]):z for z in t["swaps"]if z["seed"]==i and z["arm"]==a}
        assert len(by)==384
        for (how,j,d),v in by.items():
            live=by["story",j,d]
            assert v["changed"]==(v["fingerprint"]!=live["fingerprint"])
            assert v["repaired"]==v["event"]*(1-live["event"])
            assert v["spoiled"]==live["event"]*(1-v["event"])
            if how=="copy"or a=="original":assert v["raw"]==live["raw"]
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
        assert 1<=i<=3 and s["reserved"]>0 and s["maximum"]<=320
        arms=[e["arm"]for e in exams if e["seed"]==i]
        assert arms==[k for k in g.ARMS if k in arms] and arms[0]=="original"and len(arms)==s["arms"]
        for a in arms:g.panel(t,i,a)
        g.comparisons(t,i,arms)
    for k in count:assert t[k]==load(k),k
    print("SABLE",len(exams),"runs",len(t["items"]),"direct stories",
          len(t["later"]),"interrupted histories",sum(q["writer"]for q in t["decision"]),"writer passes")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",action="store_true",required=True)
    parser.parse_args()
    test()

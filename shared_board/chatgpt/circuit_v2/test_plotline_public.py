"""Recompute PLOTLINE gates and paired effects from public outcomes alone."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import plotline_totals as g

ROOT=Path(__file__).resolve().parent/"metrics"


def integer(v):
    return int(v)if re.fullmatch("-?[0-9]{1,9}",v)else v


def load(name):
    paths=sorted(ROOT.glob("plotline_"+name+"_[0-9][0-9].csv"))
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
    count=("panels","retained","outside","decision","switches","changes")
    t=defaultdict(list,{k:load(k)for k in base})
    exams=load("exam")
    if not (ROOT/"plotline_local.csv").exists():
        assert not exams and not any(t.values())
        print("PLOTLINE pending local tables")
        return
    with (ROOT/"plotline_local.csv").open("r",encoding="utf8",newline="")as f:small=list(csv.DictReader(f))
    assert len(small)==3 and {z["arm"]for z in small}==set(g.ARMS[1:])
    assert len({z["new"]for z in small})==3 and len({z["initial"]for z in small})==1
    assert all(float(z["serial"])<1.e-5 for z in small)
    with (ROOT/"plotline_teaching.csv").open("r",encoding="utf8",newline="") as f:lessons=list(csv.DictReader(f))
    assert [int(z["seed"])for z in lessons]==[1,2,3]
    assert all(int(z["targets"])==8192 and int(z["stories"])==4096 for z in lessons)
    with (ROOT/"plotline_starts.csv").open("r",encoding="utf8",newline="")as f: starts=list(csv.DictReader(f))
    for seed in set(z["seed"]for z in starts):
        subset=[z for z in starts if z["seed"]==seed]
        assert len(subset)==3 and {z["arm"]for z in subset}==set(g.ARMS[1:])
        for v in subset:
            assert int(v["seen"])==488 and int(v["coefficient_count"])==9345 and int(v["short_state"])==1042
            assert float(v["contact"])>0 and max(float(v[w])for w in ("matrix","difference","direct","sensed"))<.001
    if not exams:
        print("PLOTLINE 3 local tests only")
        return
    obs=load("proofs")
    assert len(obs)==11*len(exams)
    assert len(t["items"])==len(t["old"])==96*len(exams)
    assert len(t["open"])==12*len(exams)
    for z in t["items"]:
        assert z["copied"]<=z["lines"]and z["shared"]<=z["span"]
        g.check(z)
        assert z["effect"]<=z["pair"]<=z["tool"] and z["whole"]<=z["written"]
        assert 0<=z["duplicate"]<=z["trigrams"] and z["reply_stops"]<=4
    steps=load("steps")
    fits=load("fits")
    assert len(steps)==1034*len(fits)and len(fits)==sum(e["arm"]!="original"for e in exams)
    for fit in fits:
        a,i=fit["arm"],fit["seed"]
        assert fit["count"]==1024 and fit["params"]==5077291 and fit["batch"]==8
        z=[v for v in steps if v["seed"]==i and v["arm"]==a]
        assert len(z)==1034
        for m,n in ((0,range(1,75)),(1,range(65,1025))):
            assert [v["n"]for v in z if v["leg"]==m]==list(n)
        project=lambda r:{k:v for k,v in r.items()if k not in ("leg","repeat","seconds")}
        assert list(map(project,z[64:74]))==list(map(project,z[74:84]))
        assert sum(x["repeat"]for x in z)==10 and float(z[0]["read"])>0
        assert float(fit["weight"])==.25
        assert float(z[0]["binding"])>0 and float(fit["precision"])<.001
        assert 0<=fit["fixed"]<=4096
        assert float(z[0]["teacher"])>0 and float(z[0]["here"])==float(z[0]["there"])==0.
        assert all(float(z[1][k])>0 for k in ("deposit","interpret","use","read","teacher","here","there"))
        assert all(q["targets"]==8 and q["calls"]==27 and float(q["decision"])>=0 for q in z)
        assert z[0]["text"]==fit["first"] and z[-1]["text"]==fit["last"]
    for e in exams:
        assert e["state"]==29495 and len(e["matches"])==12 and e["same"]==e["matches"].count("1")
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
        assert s["pooled"]!=s["linked"]
        group=[x for x in fits if x["seed"]==i]
        assert len({v["uniform"]for v in group})<=1 and len({v["fixed"]for v in group})<=1
        assert all(v["signal"]==s["signal"] and v["field"]==s["pooled" if v["arm"]=="pooled" else "linked"]for v in group)
        for a in arms:g.panel(t,i,a)
        g.comparisons(t,i,arms)
    for k in count:assert t[k]==load(k),k
    print("PLOTLINE",len(exams),"runs",len(t["items"]),"direct stories",
          len(t["open"]),"open",sum(q["candidate"]for q in t["decision"]),"candidates")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public",action="store_true",required=True)
    parser.parse_args()
    test()

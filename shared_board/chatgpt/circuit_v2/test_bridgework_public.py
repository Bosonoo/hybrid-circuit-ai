"""Recompute free responses and counterfactuals from independent public digests."""
from collections import defaultdict
from pathlib import Path
import math
import csv
import sys
import re


def rows(name):
    for p in sorted((Path(__file__).parent/"metrics").glob("bridgework_"+name+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for r in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch(r"-?\d{1,10}",v)else v for k,v in r.items()}


def key(r):return r["actor"],r["seed"]


def verify():
    assert not sys.flags.optimize
    fits={key(x):x for x in rows("fits")}
    steps=defaultdict(dict)
    groups=defaultdict(list)
    bank={}
    tables={}
    for x in rows("steps"):
        q=key(x),x["model"]
        assert x["step"]not in steps[q]
        steps[q][x["step"]]=x
        assert math.isfinite(float(x["norm"])+float(x["loss"]))
    for k,q in fits.items():
        assert q["training"]==1152 and q["held"]==960 and q["trainable"]==263
        if not q["fit"]:continue
        left,right=(steps[k,arm]for arm in ("learned","shuffle"))
        assert len(left)==len(right)==360
        for j in range(1,361):
            a,b=left[j],right[j]
            assert a["input"]==a["order"]==b["order"]!=b["input"]
            assert a["same"]==32 and 0<=b["same"]<=30
    for r in rows("cases"):
        k=key(r)
        ix=k,r["arm"],r["ncase"]
        assert ix not in bank
        bank[ix]=r
        opening=r["task"]=="story"
        panels=("opening",r["panel"]+"_story") if opening else (r["panel"],r["panel"]+"_"+r["task"])
        assert 0<=float(r["gate"])<=1.
        assert 1<=r["length"]<=(6 if opening else 12)
        assert r["stop"]or r["length"]==(6 if opening else 12)
        assert bool(r["target"])== (not opening)
        for tag in panels:groups[k,r["arm"],tag].append(r)
    for (k,a,j),r in bank.items():
        x=bank[k,"off",j]
        assert all(x[y]==r[y]for y in ("j","panel","task","world","target","given"))
        assert r["same"]==(r["issued"]==x["issued"])
        assert r["hit"]==(r["issued"]==(r["target"]or x["issued"]))
        assert r["new_speech"]==int(r["task"]=="stop" and x["quiet"] and not r["quiet"])
        assert r["new_short"]==int(r["short"] and not x["short"])
        assert r["fixed"]==int(r["hit"] and not x["hit"])
        assert r["lost"]==int(x["hit"] and not r["hit"])
        assert r["quiet"]<=r["stop"]
        if r["target"]and r["panel"]!="retain":
            y=bank[k,a,j+(3 if r["panel"]=="challenge"else 4)*(1-2*(r["world"]%2))]
            assert y["world"]==(r["world"]^1) and y["task"]==r["task"] and y["j"]==r["j"]
            assert y["target"]!=r["target"] and y["given"]!=r["given"]
            assert r["swap"]==(r["issued"]==y["target"])
        else:assert not r["swap"]
        if a in ("open","off"):assert float(r["gate"])==float(a=="open")
        if a=="one":assert r["gate"]==bank[k,"learned",j]["gate"]
    for s in rows("panels"):
        q=key(s),s["arm"],s["panel"]
        assert q not in tables and q in groups
        tables[q]=s
        rs=groups[q]
        assert len(rs)==s["n"]
        assert len({r["j"]for r in rs})==s["groups"]
        assert s["whole"]==s["groups"]-len({r["j"]for r in rs if not r["hit"]})
        for col in "hit swap quiet stop invalid same fixed lost new_speech short new_short".split():
            assert s[col]==sum(r[col]for r in rs)
        assert abs(sum(float(r["gate"]) for r in rs)/len(rs)-float(s["permission"]))<1e-6
    assert set(groups)==set(tables)
    cases=set()
    for r in rows("decisions"):
        k=key(r)
        assert k not in cases
        cases.add(k)
        assert fits[k]["replay"]==r["replay"]
        expected={"learned","shuffle","off","open"}
        if k[0]!="bareequalres":expected.add("one")
        assert {a for (p,a,j)in bank if p==k}==expected
        for a in expected:
            assert sum(1 for p,arm,j in bank if (p,arm)==(k,a))==960
            for panel,n in zip(("common","novel","challenge","retain","opening"),(288,288,96,96,192)):
                assert tables[k,a,panel]["n"]==n
        def count(panel,arm="learned",what="hit"):return tables[k,arm,panel][what]
        def delta(panel):return count(panel)-count(panel,"off")
        low=min(map(delta,("common","novel")))
        harm=-min(delta("retain_"+t)for t in ("remember","change","talk","stop"))
        ctrl=count("novel")>count("novel","shuffle") or count("retain")-count("retain","shuffle")>=5
        extra=count("retain",what="new_speech")
        assert (low,ctrl,harm,extra)==(r["minimum_gain"],r["control"],r["maximum_drop"],r["new_speech"])
        assert [count(p)for p in ("common","novel","challenge","opening")]==[r[p]for p in ("common","novel","challenge","unchanged")]
        common,novel=(count(p,what="whole")for p in ("common","novel"))
        assert (common,novel)==(r["whole_common"],r["whole_novel"])
        core=bool(r["replay"] and count("common")>=231 and count("novel")>=202 and
             low>=58 and ctrl and harm<=1 and not extra and count("opening")>=183)
        fresh=count("challenge")>=68
        assert (r["pass_core"],r["pass_challenge"],r["candidate"],r["strong"])==(
             core,fresh,core and fresh,core and fresh and common>=18 and novel>=12)
    assert cases=={k for k,x in fits.items()if x["exam"]}
    assert cases=={k for k,a,j in bank}
    print("BRIDGEWORK",len(cases),"authors",sum(map(len,steps.values())),"updates",len(bank),"answers and starts")


if __name__=="__main__":verify()

"""Recheck the prompted arithmetic probes from private outputs and report safe tables."""
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from abacus_cases import CAP,N,TEXT,cases,mark,summaries
from abacus_run import conditions,describe,source
from abacus_exposure import digest
from ribbon_port import SheetAlphabet


def check(d,codec,mask):
    assert d["reason"] in ("end","limit") and 0<=len(d["ids"])<=CAP
    assert (d["reason"]=="limit")== (len(d["ids"])==CAP)
    assert 0<=d["blocked"]<=len(d["ids"])+int(d["reason"]=="end")
    assert all(8<=c<4096 and mask[c] for c in d["ids"])
    assert codec.decode([c-8 for c in d["ids"]])==d["text"]


def emit():
    files=defaultdict(list)
    out={}
    tagged={}
    data=list(cases())
    alpha=report.DATA/"v2books/edition1/alphabet.json"
    if not alpha.is_file():
        return
    alpha_hash=digest(alpha)
    codec=Tokenizer.from_file(str(alpha))
    mask=SheetAlphabet(alpha).mask.tolist()
    for i in (1,2,3):
        audit=Path("v2abacuscourse"+str(i))/"count.json"
        if not (report.DATA/audit).exists():
            continue
        ex=report.read(audit)
        assert ex["deck"]==mark() and ex["seed"]==i and ex["identical"]==0
        assert ex["program"]==source()["abacus_exposure"] and ex["alphabet"]==alpha_hash
        assert ex["source"]==digest(report.DATA/("v2refraindata"+str(i))/"stream.u16")
        assert len(ex["counts"])==len(data)
        files["streams"].append({k:v for k,v in ex.items() if k!="counts"})
        for r,d in zip(ex["counts"],data,strict=True):
            assert r["block"]==d["block"] and r["task"]==d["task"] and not r["exact"]
            files["exposure"].append(dict(seed=i,**r))
        tagged[i]=(digest(report.DATA/audit),ex["counts"])
    for family,i,mode in conditions():
        tag=family+str(i)
        sub=Path("v2abacus"+mode+tag)
        where=report.DATA/sub
        if (where/"settings.json").is_file():
            pre=report.read(sub/"settings.json")
            files["initial"].append(dict(tag=tag,mode=mode,deck=pre["deck"],
                       program=pre["source"]["abacus_run"],parent=pre["parent"]["sha256"],
                       reason="two fields both named right",record=digest(where/"settings.json")))
        if not (where/"result.json").exists():
            continue
        plan=report.read(sub/"verified.json")
        record=report.read(sub/"result.json")
        assert plan["parent"]["alphabet"]==alpha_hash and plan["deck"]==mark() and plan["source"]==source()
        assert (plan["trial"],plan["batch"],plan["limit"],plan["mode"])==(mode,12,CAP,"greedy")
        assert plan["parent"]["model"]==record["model"]==tag and record["trial"]==mode
        assert plan["audit"]==tagged[i][0] and digest(where/"verified.json")==record["config"]
        raw=where/"answers.private"
        assert digest(raw)==record["output"]
        packets=json.loads(raw.read_bytes())
        assert len(packets)==len(data)==len(record["details"])
        meta=dict(family=family,seed=i,trial=mode)
        exposure=defaultdict(lambda:[0,0])
        for q,d,row,e in zip(data,packets,record["details"],tagged[i][1],strict=True):
            check(d,codec,mask)
            assert row==describe(q,d)
            files["trials_"+mode+str(i)].append(dict(family=family,**row))
            val=exposure[q["task"],bool(e["sums"])]
            val[0]+=1
            val[1]+=row["passed"]
        for (task,present),(count,right) in exposure.items():
            files["pairs_practised"].append(dict(**meta,task=task,ordered_present=present,n=count,correct=right,
                course="reference" if mode=="before" else "added"))
        panels,pairs,full=summaries(record["details"])
        assert (panels,pairs,full)==(record["panels"],record["pairs"],record["full"])
        files["panels"].extend(dict(**meta,**r) for r in panels)
        files["pairs"].extend(dict(**meta,**r) for r in pairs)
        files["decisions"].append(dict(**meta,**full,seconds=record["seconds"],output=record["output"],
            receipt=record["config"],deck=mark(),batch=12,max_pieces=CAP,method="greedy",
            **plan["source"],**{"parent_"+k:v for k,v in plan["parent"].items()}))
        out[family,i,mode]=panels
    for (family,i,mode),rows in out.items():
        if mode!="before" and (family,i,"before") in out:
            for r,s in zip(rows,out[family,i,"before"],strict=True):
                assert r["task"]==s["task"]
                files["change"].append(dict(family=family,seed=i,trial=mode,task=r["task"],
                              before=s["passed"],after=r["passed"],change=r["passed"]-s["passed"]))
    for k,v in files.items():
        report.output("abacus_"+k+".csv",v)
    print("ABACUS",len(out),"fits",sum(len(rows) for rows in out.values()),"test panels")


if __name__=="__main__":
    emit()

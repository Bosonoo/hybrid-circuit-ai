"""ABSENCE. Grade learned answer choice, preservation and original physical trial."""
from collections import defaultdict
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from absence_fit import (path,config,cases,receipt,COUNT,END,ISSUES,MODELS,SOURCES,
             SIZE,STYLES,digest,sig,read,directory,EPS,STAMP,proof_case)
from absence_continue import plan,verified
import notepad_scores as exam
import report

ROOT=report.DATA
pull=exam.pull


def contrast(rows,old):
    a,b,c=(rows[k] for k in SOURCES)
    h={k:min(c[k]-a[k],c[k]-b[k]) for k in
             ("ink","empty","after_ink","after_empty","see_ink","see_blank","quiet")}
    gain=min(h["after_empty"],h["after_ink"],h["ink"])
    thresholds=min(c[k] for k in ("empty","ink","after_ink","after_empty"))
    bad=max(c["proposals"]-v["proposals"] for v in (a,b))
    original=max(old[(r,x)]-old[(r,"label")] for r in STYLES for x in ("own","plain"))
    wins=bool(h["empty"]>=18 and gain>=-1 and bad<=0)
    return dict(**h,worst=gain,threshold=thresholds,new_false=bad,old_loss=original,
                forecast=int(wins),supported=int(wins and thresholds>=22 and original<=0))


def fresh(t,who,cfg,p,deck):
    meta=pull(p/"assisted.json")
    assert meta["stage"]=="new" and meta["count"]==SIZE and meta["setup"]==sig(cfg)
    assert meta["record"]==digest(p/"teacher.private")
    replies=read(p/"teacher.private")
    rows=[]
    for j,(q,x) in enumerate(zip(deck,replies,strict=True)):
        other=dict(origin=q["other"])
        step=exam.examiner(t,dict(**who,stage="new"),j,q,other,x)
        negative=sum(1-step[k]["action"] for k in exam.PAUSE)
        target=x["other"]["actual"]
        def later(k):
            return step[k+"_last"]["word"]
        record=dict(ink=step["other"]["word"],empty=step["blank"]["word"],
           after_empty=later("blank"),after_ink=later("other"),
           see_ink=step["other"]["right"],see_blank=step["blank"]["right"],
           after_blank_action=step["blank_last"]["right"],after_ink_action=step["other_last"]["right"],
           quiet=step["quiet"]["right"],plain=step["plain"]["right"],proposals=negative,
           refused=int(x["other"]["end"] and target=="unknown"),
           pair=int(all(step[k]["right"] for k in ("other","blank","other_last","blank_last"))),
           all_words=int(all(step[k]["word"] for k in ("other","blank","other_last","blank_last"))),
           printed=int(q["topic"] and step["other"]["word"]),
           copied=int(not q["topic"] and step["other"]["word"]))
        t["cases"].append(dict(**who,example=j,field=q["field"],absence_word=q["topic"],**record))
        rows.append(record)
    stats={k:sum(x[k] for x in rows) for k in rows[0]}
    t["fresh"].append(dict(**who,proof=meta["record"],elapsed=meta["elapsed"],n=SIZE,**stats))
    return stats


def training(t,arm,i,bounds):
    folder=path(ROOT,arm,i)
    if not (folder/"settings.json").is_file():
        return
    earlier=directory(ROOT,arm,i)
    old=pull(earlier/"settings.json")
    source=proof_case(earlier,"own",old)
    cfg=pull(folder/"settings.json")
    assert cfg==config(arm,i,old,source)
    who=dict(arm=arm,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    if not (folder/"before.json").is_file():
        return
    origin=pull(folder/"before.json")
    assert origin["source"]==sig(cfg) and origin["seal"]==bounds and origin["drift"]<=EPS
    t["cache"].append(dict(**who,data=sig(bounds),drift=origin["drift"],seconds=origin["seconds"],
        **origin["inputs"],**{"cached_"+k:v for k,v in origin["cache"].items()}))
    t["practice"].append(dict(**who,lesson="own",**origin["result"]))
    models={"own":source}
    for key in ISSUES:
        if not (folder/key/"result.json").is_file():
            continue
        m=pull(folder/key/"result.json")
        trace=pull(folder/key/"training.json")
        assert m==receipt(folder,cfg,key) and m["ten"]==sig(trace[100:110])
        assert len(trace)==END and all(row["step"]==j for j,row in enumerate(trace,1))
        assert all(math.isfinite(x) for r in trace for x in r.values())
        assert sum(r["empty"] for r in trace)==96*64
        assert sum(r["ink"] for r in trace)==288*64
        for row in trace:
            t["updates"].append(dict(**who,lesson=key,**row))
        t["fits"].append(dict(**who,lesson=key,lesson_sha=m["lesson"],**{k:v for k,v in m.items()
             if k not in ("result","lesson")}))
        t["practice"].append(dict(**who,lesson=key,**m["result"]))
        models[key]=m
    if (folder/"result.json").is_file():
        assert pull(folder/"result.json")==dict(arms={k:sig(models[k]) for k in ISSUES},
                   prior=digest(folder/"before.json"),source=sig(cfg))
        return folder,who,cfg,models


def measure(t,folder,where,cfg,models,tests,deck):
    reasons={}
    original={}
    for key,fit in models.items():
        who=dict(**where,lesson=key)
        target=folder/key/"desk"
        if not (target/"settings.json").exists():
            continue
        station=pull(target/"settings.json")
        assert station==plan(cfg,key,fit)
        if (target/"new"/"assisted.json").is_file():
            reasons[key]=fresh(t,who,station,target/"new",deck)
        start=len(t["diagnostic"])
        exam.grade_one(t,who,cfg,fit,tests,{},target,plan)
        for item in t["diagnostic"][start:]:
            stage=item["stage"]
            original[(stage,key)]=sum(item[k+"_action"] for k in exam.PAUSE)
            if key=="own":
                compared=directory(ROOT,where["arm"],where["seed"])/"own"/"desk"/stage/"assisted.json"
                if compared.exists():
                    assert item["source"]==read(compared)["record"]
    if len(reasons)==len(SOURCES) and len(original)==len(SOURCES)*len(STYLES):
        t["contrast"].append(dict(**where,**contrast(reasons,original)))


def emit():
    t=defaultdict(list)
    tests,_,_=verified()
    deck,_,bounds=cases()
    for i in (1,2,3):
        for arm in MODELS:
            data=training(t,arm,i,bounds)
            if data:
                measure(t,*data,tests,deck)
    print("ABSENCE",len(t["fits"]),len(t["contrast"]),len(t["histories"]),len(t["decisions"]))
    for group,rows in t.items():
        if not rows:
            continue
        chunk=dict(proofs=1250,attempts=2200,assisted=3000,updates=2000).get(group)
        if chunk is None:
            report.output("absence_"+group+".csv",rows)
        else:
            for j in range(0,len(rows),chunk):
                report.output("absence_"+group+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])


if __name__=="__main__":
    emit()

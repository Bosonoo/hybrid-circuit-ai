"""Compact public SIGNPOST tables. Input and weight archives remain local."""
from pathlib import Path
import math
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from signpost_train import (LR,WD,BETAS,BATCH,SIZE,STEPS,SALT,GAIN,LOCK,files,
        digest,directory,KINDS,signature)
from signpost_world import lock,stamp,PANEL
from signpost_run import TRIALS,config
from signpost_grade import score,result,compare

R=report.DATA


def check_fit(path,i,mode,t):
    meta=dict(seed=i,kind=mode)
    opts=report.read(path/"settings.json")
    assert opts["kind"]==mode and opts["seed"]==i and opts["code"]==files()
    assert opts["holdout"]==LOCK and opts["count"]==8608 and opts["state"]==66
    assert opts["width"]==SIZE and opts["gain"]==GAIN and opts["course"]==SALT
    assert (opts["steps"],opts["batch"],opts["lr"],opts["wd"],opts["betas"])==(
        STEPS,BATCH,LR,WD,list(BETAS))
    assert opts["fixed"]==499 and opts["unused"]==96
    fit=report.read(path/"result.json")
    assert fit["settings"]==signature(opts) and fit["exact"]==list(range(101,111))
    assert fit["course"]==signature([a["course"] for a in fit["steps"]])
    assert fit["parameters"]==digest(R/path/"parameters.f32")==fit["steps"][-1]["parameters"]
    assert digest(R/path/"save100.pt")==fit["save"] and len(fit["steps"])==STEPS
    for j,a in enumerate(fit["steps"],1):
        assert j==a["step"] and all(math.isfinite(a[k]) and a[k]>=0 for k in ("loss","norm"))
        assert len(a["correct"])==6 and all(0<=c<=BATCH for c in a["correct"])
        t["training"].append(dict(**meta,step=j,loss=a["loss"],norm=a["norm"],batch=a["course"],
                   weights=a["parameters"],**{"correct_"+str(p+1):v for p,v in enumerate(a["correct"])}))
    names=("steps","lr","wd","batch","model","width","count","fixed","unused","state","holdout","hand","parent")
    record=dict(**meta,**{k:opts[k] for k in names},final=fit["parameters"],course=fit["course"],
                seconds=fit["seconds"],proof=fit["save"],setup=signature(opts),exact=len(fit["exact"]),
                **opts["code"])
    t["fits"].append(record)
    return record


def inspect(t,i,mode):
    path=directory(Path(),mode,i)
    if not (R/path/"result.json").is_file():
        return None
    check_fit(path,i,mode,t)
    if not (R/path/"conditions.json").is_file():
        return None
    cfg=report.read(path/"conditions.json")
    assert cfg==config(R/path)
    stats={}
    markers={}
    ids={}
    for condition in TRIALS:
        f=path/(condition+".json")
        if not (R/f).is_file():
            continue
        doc=report.read(f)
        assert doc["config"]==signature(cfg) and doc["mode"]==condition
        assert doc["trace"]==digest(R/f.with_suffix(".npz"))
        with np.load(R/f.with_suffix(".npz"),allow_pickle=False) as pack:
            series={k:pack[k] for k in pack.files}
        assert doc["evidence"]==stamp(*(series[k] for k in sorted(series)))
        ids[condition]=doc["evidence"]
        markers[condition]=digest(R/f)
        row,phases,trials=score(condition,doc["inputs"],series)
        stats[condition]=row
        meta=dict(seed=i,kind=mode,panel=condition)
        t["panels"].append(dict(**meta,**row,elapsed=doc["seconds"],source=markers[condition],
                   replay=doc["trace"],digest=ids[condition],deck=doc["inputs"]["scene"]))
        for key,x in phases.items():
            t["actions"].append(dict(**meta,screen=key,n=len(x["first"]),
                         **{k:int(v.sum()) for k,v in x.items() if k not in ("choose","hit","target","first")},
                         delivered=int((x["first"]>0).sum())))
            for j in range(len(x["first"])):
                t["details"].append(dict(**meta,screen=key,pair=j//2,side=j%2,
                                          **{k:int(v[j]) for k,v in x.items()}))
        for j in range(len(trials["first"])):
            t["pairs"].append(dict(**meta,pair=j,**{k:int(v[j]) for k,v in trials.items()}))
    if not (R/path/"exam.json").is_file():
        return None
    assert report.read(path/"exam.json")==dict(config=signature(cfg),trials=markers)
    assert set(markers)==set(TRIALS)
    assert all(ids[k]==ids["single"] for k in ("sham","restart","delay"))
    val=result(stats)
    t["decisions"].append(dict(seed=i,kind=mode,**val))
    return val


def emit():
    assert signature(lock())==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        a,b=[inspect(t,i,k) for k in KINDS]
        matches=[r for r in t["fits"] if r["seed"]==i]
        assert len({(x["course"],x["model"],x["hand"]) for x in matches})<=1
        if a is not None and b is not None:
            t["effects"].append(dict(seed=i,**compare(a,b)))
    print("SIGNPOST",len(t["fits"]),len(t["decisions"]),len(t["details"]))
    for key,rows in t.items():
        if not rows:
            continue
        width=dict(details=5500,pairs=6000,training=2800).get(key,len(rows))
        for j in range(0,len(rows),width):
            suffix=("_%02d"%(j//width+1)) if key in ("details","pairs","training") else ""
            report.output("signpost_"+key+suffix+".csv",rows[j:j+width])


if __name__=="__main__":
    emit()

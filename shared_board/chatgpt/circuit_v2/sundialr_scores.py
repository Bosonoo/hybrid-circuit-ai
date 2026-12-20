"""Regrade both schedules, event pairs, calibration swaps and generalisation."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from sundialr_fit import settings,ARMS,PANELS,NOVEL,digest,STEPS,sign,seal,LOCK,code,panel,first_settings
from sundialr_world import PRIOR,CYCLE
from sundial_scores import CONDS,contrast,grade,summary
import report


def record(doc,z,pack,t,base,ref):
    a,times,ok,err,within=grade(pack,doc)
    if ref is None or z=="second":
        ref=(a,times,ok,err,within)
    ra,rt,rok,re,rin=ref
    if z in ("normal","dense","sparse","irregular","long","stretched",*NOVEL):
        saved=rt*(2 if z in ("long","stretched") else 1)
        delta=np.abs(saved-times)
        pairs=dict(stable=int((ra==a).all(1).sum()),paired_time20=int((delta<=20).all(1).sum()),
               paired_mae=float(delta.mean()),together=int((ok.all(1)&within.all(1)&rok.all(1)&rin.all(1)).sum()))
    else:
        pairs={}
    q=dict(**base,panel=z)
    out=dict(**q,**summary(ok,err,within),**pairs,seconds=doc["seconds"],frames=doc["frames"],
        ms=doc["elapsed"],end=doc["final"],sample=doc["sample"],restart=doc["max_delta"],
        flipped=int((a[::2,1:]!=a[1::2,1:]).any(1).sum()),
        opposite_pairs=int((ok.all(1)&within.all(1)).reshape(-1,2).all(1).sum()))
    t["panels"].append(out)
    for i,key in enumerate(("initial","twin")):
        t["sources"].append(dict(**q,key=key,**summary(ok[i::2],err[i::2],within[i::2])))
    truth=pack.goal[:,-1].tolist()
    true_time=pack.time[:,-1].tolist()
    for j in range(len(a)):
        t["items"].append(dict(**q,trial=j,first=j%2==0,shown=truth[j][0],current=truth[j][1],
             prior=truth[j][2],shown_out=int(a[j,0]),current_out=int(a[j,1]),prior_out=int(a[j,2]),
             recent=true_time[j][0],earlier=true_time[j][1],recent_out=float(times[j,0]),
             earlier_out=float(times[j,1]),correct=int(ok[j].all() and within[j].all())))
    return out,ref


def reference(arm,i,folder,packs,t):
    path=Path("v2sundial"+arm+str(i))
    prior=report.read(path/"settings.json")
    assert prior==first_settings(arm,i)
    record0=report.read(path/"fit.json")
    assert record0["config"]==sign(prior) and record0["sha"]==digest(report.DATA/path/"final.f32")
    source=digest(report.DATA/path/"fit.json")
    ref=None
    rows={}
    for name in PANELS:
        out=path/(name+".json") if name in PRIOR else folder/("control_"+name+".json")
        if not (report.DATA/out).exists():
            continue
        x=report.read(out)
        assert x["source"]==source
        if name=="normal" and (report.DATA/folder/"control_normal.json").exists():
            r=report.read(folder/"control_normal.json")
            assert all(r[k]==x[k] for k in x if k!="seconds")
        head=dict(arm=arm,seed=i,course="old")
        rows[name],ref=record(x,name,packs[name],t,head,ref)
    return rows,record0


def gains(arm,i,prior,now,t):
    up=[]
    stay=[]
    for name in PANELS:
        a,b=prior[name],now[name]
        assert a["sample"]==b["sample"]
        diff={k:b[k]-a[k] for k in ("words","correct","timed","mae","flipped","opposite_pairs")}
        t["differences"].append(dict(arm=arm,seed=i,panel=name,**diff))
        if name in ("thirds","mixed"):
            up.extend([diff["words"],diff["correct"]])
        if name in ("normal","second"):
            stay.extend([diff["words"],diff["correct"]])
    t["schedule"].append(dict(arm=arm,seed=i,minimum_gain=min(up),minimum_hold=min(stay),
                        effect=int(min(up)*20>=256 and min(stay)*50>=-256)))


def inspect(arm,seed,packs,t):
    folder=Path("v2sundialr"+arm+str(seed))
    def exists(k):
        return (report.DATA/folder/(k+".json")).is_file()
    if not exists("settings"):
        return {}
    cfg=report.read(folder/"settings.json")
    assert cfg==settings(arm,seed)
    base=dict(arm=arm,seed=seed)
    earlier,previous=reference(arm,seed,folder,packs,t)
    rows={}
    t["settings"].append(dict(**base,config=sign(cfg),**report.subset(cfg,
        "states sense outputs count initial initial_seed salt held rate decay batch steps clip age beta engine seal hold"),**cfg["code"]))
    if not exists("fit"):
        return rows
    fit=report.read(folder/"fit.json")
    assert fit["config"]==sign(cfg) and fit["restart"]==list(range(101,111))
    assert fit["sha"]==digest(report.DATA/folder/"final.f32")
    weight=digest(report.DATA/folder/"fit.json")
    logs=fit["updates"]
    assert [x["step"] for x in logs]==list(range(1,STEPS+1))
    assert all(np.isfinite(list(row.values())).all() and row["max"]<1.415 for row in logs)
    assert all(r["frames"]==1+25*CYCLE[(r["step"]-1)%4] for r in logs)
    assert sum(r["frames"] for r in logs)==STEPS*51
    t["updates"].extend(dict(**base,**r) for r in logs)
    t["fits"].append(dict(**base,course=fit["course"],initial=cfg["initial"],sha=fit["sha"],seconds=fit["seconds"],
      prior=previous["sha"],before=previous["seconds"],
      original_targets=sum(r["n"] for r in previous["updates"])//3,
      trained_targets=sum(r["n"] for r in logs)//3,start=logs[0]["loss"],end=logs[-1]["loss"],updates=len(logs),repeats=len(fit["restart"]),positions=cfg["batch"]*STEPS*51))
    ref=None
    for key in PANELS:
        if exists(key):
            raw=report.read(folder/(key+".json"))
            assert raw["source"]==weight
            assert ref is not None or key=="normal"
            rows[key],ref=record(raw,key,packs[key],t,dict(**base,course="varied"),ref)
    if len(rows)==len(PANELS):
        gains(arm,seed,earlier,rows,t)
        t["decisions"].append(dict(**base,floor=min(x["correct"] for x in rows.values()),
             words=min(x["words"] for x in rows.values()),passed=min(x["passed"] for x in rows.values())))
    return rows


def contrast(ref,test):
    gaps={k:test[k]["correct"]-ref[k]["correct"] for k in ("normal","dense","preview")}
    hit=int(min(gaps["dense"],gaps["preview"])*20>=256 and gaps["normal"]*50>=-256)
    return dict(**gaps,word_dense=test["dense"]["words"]-ref["dense"]["words"],
              word_preview=test["preview"]["words"]-ref["preview"]["words"],effect=hit)


def emit():
    assert seal()==LOCK
    packs={k:panel(k) for k in PANELS}
    t=defaultdict(list)
    for i in (1,2,3):
        scores={k:inspect(k,i,packs,t) for k in ARMS}
        assert len({(d["course"],d["initial"]) for d in t["fits"] if d["seed"]==i})<=1
        for a,b in CONDS:
            if min(len(scores[a]),len(scores[b]))==len(PANELS):
                t["effects"].append(dict(seed=i,control=a,method=b,**contrast(scores[a],scores[b])))
    print("SUNDIALR",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k in ("items","updates"):
            for j in range(0,len(rows),2800):
                report.output("sundialr_"+k+"_"+str(1+j//2800).zfill(2)+".csv",rows[j:j+2800])
        else:
            report.output("sundialr_"+k+".csv",rows)


if __name__=="__main__":
    emit()

"""SUNDIAL. Rebuild ages and counterfactual cases without opening any weights."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

from sundial_fit import settings,ARMS,PANELS,digest,STEPS,sign,seal,LOCK,code,panel
import report

CONDS=(("real","event"),("orbit","turn"),("real","orbit"),("event","turn"),("gru","elapsed"))


def grade(data,z):
    assert z["n"]==256==z["swap"] and z["sample"]==code(data)
    assert z["restored"]==z["frames"]//2 and z["max_delta"]<=1.e-5
    a=np.array(z["visible"])
    t=np.array(z["age"])
    assert a.shape==(256,3) and t.shape==(256,2) and np.isfinite(t).all()
    hits=a==data.goal[:,-1].numpy()
    error=np.abs(t-data.time[:,-1].numpy())
    within=error<=20.
    return a,t,hits,error,within


def summary(matches,errors,within):
    ok=matches.all(1)
    both=within.all(1)
    n=len(ok)
    solved=ok&both
    return dict(n=n,seen=int(matches[:,0].sum()),current=int(matches[:,1].sum()),prior=int(matches[:,2].sum()),
      words=int(ok.sum()),timed=int(both.sum()),correct=int(solved.sum()),current20=int(within[:,0].sum()),
      prior20=int(within[:,1].sum()),recent_ms=float(errors[:,0].mean()),earlier_ms=float(errors[:,1].mean()),
      mae=float(errors.mean()),passed=int(10*solved.sum()>=9*n and 20*ok.sum()>=19*n))


def record(doc,z,pack,t,base,ref):
    a,times,ok,err,within=grade(pack,doc)
    if ref is None:
        ref=(a,times,ok,err,within)
    ra,rt,rok,re,rin=ref
    if z in ("normal","dense","sparse","irregular","long","stretched"):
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


def inspect(arm,seed,packs,t):
    folder=Path("v2sundial"+arm+str(seed))
    def exists(k):
        return (report.DATA/folder/(k+".json")).is_file()
    if exists("settings_before_fit"):
        prev=report.read(folder/"settings_before_fit.json")
        assert digest(report.DATA/folder/"settings_before_fit.json")=="5147a5da2f2656087667479defd5eeec5d042963da0fbe653f654b93dba73518"
        t["halts"].append(dict(arm=arm,seed=seed,step=0,reason="reader signature",initial=prev["initial"],
                           code=prev["code"]["sundial_fit"],config=sign(prev)))
    if not exists("settings"):
        return {}
    cfg=report.read(folder/"settings.json")
    assert cfg==settings(arm,seed)
    base=dict(arm=arm,seed=seed)
    rows={}
    t["settings"].append(dict(**base,config=sign(cfg),**report.subset(cfg,
        "states sense outputs count initial initial_seed salt held rate decay batch steps clip age beta engine seal"),**cfg["code"]))
    if not exists("fit"):
        return rows
    fit=report.read(folder/"fit.json")
    assert fit["config"]==sign(cfg) and fit["restart"]==list(range(101,111))
    assert fit["sha"]==digest(report.DATA/folder/"final.f32")
    weight=digest(report.DATA/folder/"fit.json")
    logs=fit["updates"]
    assert [x["step"] for x in logs]==list(range(1,STEPS+1))
    assert all(np.isfinite(list(row.values())).all() and row["max"]<1.415 for row in logs)
    t["updates"].extend(dict(**base,**r) for r in logs)
    t["fits"].append(dict(**base,course=fit["course"],initial=cfg["initial"],sha=fit["sha"],seconds=fit["seconds"],
      start=logs[0]["loss"],end=logs[-1]["loss"],updates=len(logs),repeats=len(fit["restart"]),positions=cfg["batch"]*STEPS*51))
    ref=None
    for key in PANELS:
        if exists(key):
            raw=report.read(folder/(key+".json"))
            assert raw["source"]==weight
            assert ref is not None or key=="normal"
            rows[key],ref=record(raw,key,packs[key],t,base,ref)
    if len(rows)==len(PANELS):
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
    print("SUNDIAL",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k in ("items","updates"):
            for j in range(0,len(rows),4000):
                report.output("sundial_"+k+"_"+str(1+j//4000).zfill(2)+".csv",rows[j:j+4000])
        else:
            report.output("sundial_"+k+".csv",rows)


if __name__=="__main__":
    emit()

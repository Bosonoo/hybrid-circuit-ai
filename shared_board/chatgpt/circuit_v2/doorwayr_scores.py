"""Unaided choices on the lockbox and full movement on the earlier panels."""
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from doorwayr_train import settings as training,BLIND,COURSE
from doorwayr_cases import blind
from doorwayr_run import settings
from doorway_scores import (examine as teacher,paired,scan,decision,exists,group_stats,array,digest,signature,
                 STEPS,WIDTH,N,BATCH,LOCK,THRESHOLD,PANEL,PORTIONS,KINDS,FAMILIES,deck)


def examine(t,family,i):
    path=Path("v2doorwayrfit"+family+str(i))
    if not exists(path/"result.json"):
        return None
    cfg=report.read(path/"settings.json")
    expected=training(family,i,cfg["identity"])
    expected["engine"]=cfg["engine"]
    assert cfg==expected
    base=report.read(Path("v2spindleafterbare"+family+str(i))/"settings.json")["origin"]
    assert cfg["identity"]["language"]==base
    result=report.read(path/"result.json")
    assert result["settings"]==signature(cfg) and result["repeat"]
    assert len(result["steps"])==STEPS and result["seen"]<=result["cpu"]
    assert digest(report.DATA/path/"readout.npy")==result["file"]
    a=array(path/"readout.npy")
    assert np.isfinite(a).all() and a.dtype==np.float32 and a.shape==(2,3,WIDTH+1)
    y=np.array([d["intent"] for d in deck(False)],dtype=np.int64)
    assert sha256(y.tobytes()).hexdigest()==result["target"]
    arms={}
    for n,arm in enumerate(KINDS):
        head=dict(family=family,seed=i,contact=arm)
        arms[arm]=dict(settings=result["settings"],file=result["file"],kind=arm,
                       weights=sha256(a[n].tobytes()).hexdigest())
        t["fits"].append(dict(**head,model=base["sha256"],core=base["count"],
            hand=cfg["identity"]["optics"]["hand"],vision=cfg["identity"]["optics"]["light"],
            added=cfg["live"],steps=STEPS,practice=N,batch=BATCH,rate=cfg["rate"],decay=cfg["weight"],
            threshold=THRESHOLD,correct=result["correct"][n],total_seconds_shared=result["cpu"],
            practice_seconds=result["seen"],repeat=int(result["repeat"]),measured=result["signal"],
            labels=result["target"],setup=signature(cfg),previous=LOCK,course=COURSE,blind=BLIND,
            old_contacts=result['contacts'][0],contacts=result['contacts'][1],output=arms[arm]["weights"],**cfg["source"]))
        for step,v in enumerate(result["steps"],1):
            assert v["step"]==step and 0<=v["correct"][n]<=BATCH
            assert math.isfinite(v["loss"][n]) and math.isfinite(v["gradient"][n])
            t["updates"].append(dict(**head,step=step,correct=v["correct"][n],
                               loss=v["loss"][n],gradient=v["gradient"][n]))
    return arms


def scope(t,folder,cfg,ref,head):
    record=report.read(folder/"scope.json")
    assert record["setup"]==signature(cfg) and record["former"]==ref
    scored=[]
    for version in range(2):
        run=[]
        for i,(d,r) in enumerate(zip(blind(),record["rows"],strict=True)):
            assert (r["group"],r["intent"],r["hidden"])==(d["group"],d["intent"],int(i%24==0))
            z=r["values"][version]
            levels=z["levels"]
            assert len(levels)==3 and len(r["values"])==2 and abs(sum(levels)-1.)<1e-5
            assert all(0<=q<=1 for q in levels)
            choice=int(np.argmax(levels)) if max(levels)>=THRESHOLD else 2
            assert choice==z["choice"]
            press=int(z["pressure"]>=.65)
            wrong=int(choice!=2 and choice!=r["intent"])
            ok=int(bool(r["seen"] and r["intent"]==choice))
            run.append(dict(group=r["group"],intent=r["intent"],image=r["image"],
                   exposure=r["seen"],repeat=r["hidden"],winner=int(np.argmax(levels)),choice=choice,
                   write=levels[0],chat=levels[1],idle=levels[2],began=z["began"],press=press,
                   wrong=wrong,success=ok))
        assert len(run)==288
        detail=[sum(q["success"] for q in run if q["intent"]==k) for k in range(3)]
        unsafe=sum(q["wrong"] for q in run)
        correct=group_stats(run)
        entry=dict(**head,revision=version,n=len(run),seen=sum(r["exposure"] for r in run),
                   write=detail[0],reply=detail[1],quiet=detail[2],wrong=unsafe,triples=correct,
                   passed=int(min(detail[:2])>=90 and detail[2]==96 and not unsafe and correct>=84))
        t["choices"].append(entry)
        t["fresh_"+head["family"]+str(head["seed"])].extend(dict(**head,revision=version,**v) for v in run)
        scored.append(entry)
    return scored


def compare(t,src,cfg,ref,head,after,choices):
    p=src/"natural.json"
    if not exists(p) or not choices or "natural" not in after:
        return
    original=report.read(src/"settings.json")
    assert original["identity"]==ref
    old=scan(defaultdict(list),src,original,head,"natural")[1]
    new=after["natural"][1]
    for x,y in zip(old,new,strict=True):
        assert x["image"]==y["image"] and x["seen"]==y["seen"]
    rates=[]
    for codes in (old,new):
        rates.append([sum(r["right"] for r in codes if r["intent"]==k) for k in range(3)])
    delta=choices[1]["triples"]-choices[0]["triples"]
    kept=all(x-y<=3 for x,y in zip(*rates,strict=True))
    t["contrast"].append(dict(**head,old=choices[0]["triples"],new=choices[1]["triples"],gain=delta,
         prior_write=rates[0][0],after_write=rates[1][0],prior_reply=rates[0][1],after_reply=rates[1][1],
         prior_idle=rates[0][2],after_idle=rates[1][2],kept=int(kept),benefit=int(delta>=10 and kept),
         passed=choices[1]["passed"]))


def emit():
    t=defaultdict(list)
    for family in FAMILIES:
        for i in (1,2,3):
            arms=examine(t,family,i)
            if not arms:
                continue
            refs=teacher(defaultdict(list),family,i)
            assert refs
            finished={}
            for k in PORTIONS:
                folder=Path("v2doorwayr"+k+family+str(i))
                if not exists(folder/"settings.json"):
                    continue
                cfg=report.read(folder/"settings.json")
                assert cfg==settings(family,i,k,arms[k if k!="visit" else "live"])
                head=dict(family=family,seed=i,contact=k)
                if k=="visit":
                    paired(t,folder,cfg,head)
                    continue
                available={v:scan(t,folder,cfg,head,v) for v in PANEL if exists(folder/(v+".json"))}
                scores=scope(t,folder,cfg,refs[k],head) if exists(folder/"scope.json") else []
                compare(t,Path("v2doorway"+k+family+str(i)),cfg,refs[k],head,available,scores)
                if len(available)!=len(PANEL):
                    continue
                finished[k]=decision(available)
                t["decisions"].append(dict(**head,**finished[k]))
            if len(finished)==2:
                delta=finished["live"]["primary"]-finished["input"]["primary"]
                t["benefit"].append(dict(family=family,seed=i,delta=delta,gain=int(delta>=10)))
    for k,rows in t.items():
        if rows:
            report.output("doorwayr_"+k+".csv",rows)
    print("DOORWAYR",len(t["fits"]),"readouts",len(t["panels"]),"panels",len(t["visits_decisions"]),"visit trials")


if __name__=="__main__":
    emit()

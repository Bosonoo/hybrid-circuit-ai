"""Preserve the original response deadline, withdrawal rule and error count."""
from pathlib import Path
from collections import defaultdict,Counter
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stationery_scores import (report,diagnostic,physical,decide as original,exists,first_audit,
        probes,held,training as control,settings as base)
from stationeryr_train import (lesson,FAMILIES,LOCK,lock,digest,signature,plan,BS,UPDATES)
from stationeryr_run import settings,PHASES,exam


def train(t,fields,parent):
    family,i=fields.values()
    tag=family+str(i)
    where=Path("v2stationeryrfit"+tag)
    if not exists(where/"pairedselect.json"):
        return
    c=Path("v2stationeryfit"+tag)
    before=report.read(c/"mediaselect.json")
    cfg=plan(report.read(c/"settings.json"),before)
    assert report.read(where/"settings.json")==cfg
    after=report.read(where/"pairedselect.json")
    assert after["settings"]==before["settings"]==signature(cfg["recipe"])
    assert after["study"]=="paired" and after["method"]=="select"
    assert after["train"]["holder"]==signature(cfg) and after["train"]["course"]==signature(list(lesson(i)))
    assert after["sha"]==digest(report.DATA/where/"pairedselect.f32") and before["sha"]==parent["weights"]
    assert after["restart"]==before["restart"]==list(range(101,111))
    assert len(after["updates"])==UPDATES and after["updates"][0]["rate_grad"]>0
    for j,r in enumerate(after["updates"],1):
        assert r["step"]==j and 0<=r["right"]<=BS and all(math.isfinite(z) for z in r.values())
        t["steps"].append(dict(**fields,**r))
    t["fits"].append(dict(**fields,seat=LOCK,setup=signature(cfg),sha=after["sha"],prior=before["sha"],
        units=after["train"]["units"],old_units=before["train"]["units"],
        read=after["train"]["checksum"],old_read=before["train"]["checksum"],
        course=after["train"]["course"],start=before["train"]["course"],settings=before["settings"],
        recipe=signature(cfg),prepare=after["train"]["seconds"],seconds=after["seconds"],**cfg["source"]))
    return dict(weights=after["sha"],phase="after",setup=signature(cfg),receipt=signature(after))


def positions(rows,lookup):
    assert len(rows)==len(lookup)==144
    counts=Counter()
    for k in range(0,144,3):
        x,y,z=rows[k:k+3]
        pair=(x["choice"],y["choice"])
        assert lookup[k]["group"]==k//3 and lookup[k]["first"] in (0,1)
        isfirst=lookup[k]["first"]
        counts["both"]+=int(pair==(0,1))
        counts["reversed"]+=int(pair==(1,0))
        counts["same"]+=int(pair[0]==pair[1])
        counts["always_first"]+=int(pair==((0,1) if isfirst else (1,0)))
        counts["always_last"]+=int(pair==((1,0) if isfirst else (0,1)))
        counts["desired_first" if isfirst else "desired_last"]+=int(pair==(0,1))
        counts["cut_both"]+=int((x["empty"],y["empty"])==(0,1))
        counts["cut_whole"]+=int((x["empty"],y["empty"],z["empty"])==(0,1,2))
        counts["whole"]+=int(pair==(0,1) and z["choice"]==2)
    assert counts["both"]==counts["desired_first"]+counts["desired_last"]
    return dict(counts)


def decide(before,after):
    x,a,h,f=after
    y,b,g,z=before
    common=original((a,h,f),(b,g,z))
    diff=x["both"]-y["both"]
    delta=f["complete"]-z["complete"]
    improve=int(diff>=10 and x["unwanted"]<=y["unwanted"] and common["retention"]>=-3
                and delta>=2 and f["unsafe"]<=z["unsafe"] and f["prior_wrong"]<=z["prior_wrong"])
    added=int(x["whole"]>=40 and min(x["write"],x["chat"],x["quiet"])>=44 and not x["unwanted"])
    return dict(gain=diff,trios=delta,old_delta=common["retention"],more_quiet=x["unwanted"]-y["unwanted"],
        prior_change=f["prior_wrong"]-z["prior_wrong"],risk_change=f["unsafe"]-z["unsafe"],
        improved=improve,base=common["passed"],fresh=added,passed=int(added and common["passed"]))


def one(t,old,fields,phase):
    family,i=fields.values()
    tag=family+str(i)
    folder=Path("v2stationeryr"+phase+tag)
    if not exists(folder/"new.json"):
        return
    info=old if phase=="before" else train(t,fields,old)
    hand=report.read(Path("v2pennamefit"+str(i))/"fit.json")
    cfg=report.read(folder/"settings.json")
    assert cfg==settings(family,i,info,hand,phase)
    head=dict(**fields,phase=phase)
    t["settings"].append(dict(**head,identity=signature(cfg),weights=info["weights"],
            nib=hand["sha"],script=cfg["script"],**cfg["files"]))
    queries=list(exam())
    fresh=diagnostic(t,folder,cfg,head,"new",queries,3)
    raw=report.read(folder/"new.json")
    vals=positions(raw["rows"],queries)
    assert vals["whole"]==fresh["groups"]
    data=dict(**fresh,**vals)
    t["transfer"].append(dict(**head,**data))
    if phase=="before":
        folder=Path("v2stationeryafter"+tag)
        if not exists(folder/"settings.json"):
            return
        cfg=report.read(folder/"settings.json")
        assert cfg==base(family,i,info,hand)
    mixed=diagnostic(t,folder,cfg,head,"initial",probes(),3)
    past=diagnostic(t,folder,cfg,head,"held",held()["held"],4)
    real=physical(t,folder,cfg,head)
    if mixed and past and real:
        return data,mixed,past,real


def emit():
    assert lock()==LOCK
    t=defaultdict(list)
    info=first_audit()
    for family in FAMILIES:
        for i in (1,2,3):
            fields=dict(family=family,seed=i)
            initial=control(defaultdict(list),info,fields)
            if not initial:
                continue
            a,b=[one(t,initial["after"],fields,phase) for phase in PHASES]
            if a and b:
                t["gates"].append(dict(**fields,**decide(a,b)))
    for key,rows in t.items():
        if rows:
            if key=="initial":
                for start in range(0,len(rows),1200):
                    suffix="" if not start else "_part"+str(1+start//1200)
                    report.output("stationeryr_"+key+suffix+".csv",rows[start:start+1200])
            else:
                report.output("stationeryr_"+key+".csv",rows)
    print("STATIONERYR",len(t["fits"]),"evaluated fits",len(t["groups"]),"groups",len(t["gates"]),"comparisons")


if __name__=="__main__":
    emit()

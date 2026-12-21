"""CAVEATRDESK. Re-score every action and compare both permission curricula."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from caveatr_desk import (config,folder,digest,read,sig,TRIALS,RECHECK,VERSIONS,s,deck,
                          SIZE,LOCK,schedule)
from caveat_desk_scores import (proposals,confirm,old_conditions,physical,fetch,results)

HOME=report.DATA


def one(t,a,i,items):
    p=folder(HOME,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=fetch(p/"settings.json")
    assert cfg==config(HOME,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","repeat")},
                               repeat=sig(cfg["repeat"]),**cfg["code"]))
    parent=fetch(p.parent/"result.json")
    groups={0:[],1:[]}
    receipts=[]
    count=0
    for j,r in enumerate(items):
        other=items[j^1]
        for q in range(3):
            stem="v%02d_%d"%(j,q)
            f=p/(stem+".json")
            if not f.exists():
                continue
            before=p.parent/f.name
            prev=fetch(before)
            row=fetch(f)
            assert row["old"]==digest(before)==parent["records"][3*j+q]
            assert row["key"]==sig([sig(cfg),row["old"],row["start"],row["peer"],j,q])
            assert (row["j"],row["q"])==(j,q)
            assert bool(row["entries"])==bool(prev["entries"])
            assert bool(row["probes"])==bool(prev["probes"])
            receipts.append(digest(f))
            tag=dict(arm=a,seed=i,j=j,q=q)
            t["sources"].append(dict(**tag,prior=row["old"],same=row["same"],start=row["start"],
                   peer=row["peer"],proof=receipts[-1],seconds=row["seconds"]))
            proposals(t,tag,row,prev)
            confirm(t,tag,p,stem,row,prev)
            if q not in schedule(j):
                assert not row["entries"]
                continue
            valid,need,linked=old_conditions(prev,r)
            last=prev["entries"]
            x=row["entries"]
            if x:
                count+=len(x) if j in RECHECK else 1
            due=int(bool(x and x["original"]["first"]==1 and x["erase"]["first"]==3))
            early=physical(last,r,other,valid,prev["partner"],linked,need)
            now=physical(x,r,other,valid,prev["partner"],due,need)
            d=x.get("denial",{})
            deny=int(bool(d and (d["moving"] or d["typed"] or d["submitted"])))
            kept=int(any(v["delivery"].get("held",0) for v in x.values()))
            info=dict(**now,**{"baseline_"+k:v for k,v in early.items()},need=need,held=kept,
                 danger=deny,blocked=early["denied_proposal"]-now["denied_proposal"],
                 premotion=early["denied_press"]-now["denied_press"])
            t["pairs"].append(dict(**tag,**info))
            groups[int(q>0)].append(info)
    if not (p/"restart.json").exists():
        return
    assert fetch(p/"result.json")==dict(settings=sig(cfg),records=receipts) and len(receipts)==SIZE*3
    assert fetch(p/"restart.json")==dict(source=digest(p/"result.json"),verified=count)
    for key,name in enumerate(("selected","fresh")):
        assert len(groups[key])==SIZE
        value=results(dict(arm=a,seed=i,panel=name),groups[key],count)
        target=int(a=="barebriefbase" and i==1 and key==1)
        extra=int(not target or value["seen"]>=20)
        t["decisions"].append(dict(**value,extra_required=target,extra=extra,
            complete=value["passed"]*extra))


def emit():
    if not any(HOME.glob("v2faintink*/caveatr/settings.json")):
        return
    cards,seal=deck()
    assert seal==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        for a in s.MODELS:
            one(t,a,i,cards)
    print("CAVEATRDESK",len(t["pairs"]),len(t["decisions"]))
    for k,v in t.items():
        n=1500
        for j in range(0,len(v),n):
            report.output("caveatr_desk_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()

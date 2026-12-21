"""CAVEATDESK. Compare same-actor initial menu and verified keyboard events."""
from collections import defaultdict
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from caveat_desk import (config,folder,digest,read,sig,TRIALS,RECHECK,decision,VERSIONS,s,deck,
                        SIZE,LOCK,schedule,apply,identities)
from faintink_scores import (physical,compare,evidence_bound,evidence,grade,modal,fetch)

HOME=report.DATA


def old_conditions(prev,r):
    before=prev["probes"].get("original",{})
    after=prev["probes"].get("erase",{})
    left=grade(before,prev["opened"],r["origin"])
    right=grade(after,prev["opened"],r["origin"])
    valid=left["eligible"]*right["eligible"]
    need=left["direct"]*right["offer"]*(1-right["direct"])
    linked=compare(before,after)["switch"]
    return valid,need,linked


def proposals(t,tag,z,earlier):
    for k in TRIALS:
        pre=z["probes"].get(k)
        if not pre:
            continue
        if k!="denial":
            old=earlier["probes"][k]
            assert pre["original"]==old["first"] and pre["image"]==old["image"]
            assert pre["before"]==old["route"]
        if k in earlier["entries"]:
            raw=earlier["entries"][k]
            assert raw["initial"]==pre["before"] and raw["first"]==pre["original"]
        if pre["original"]<0:
            assert not pre["modes"] and pre["first"]==pre["original"]
            continue
        assert set(pre["modes"])==set(VERSIONS)
        assert modal(pre["before"])==pre["original"]
        for name,row in pre["modes"].items():
            confidence=row["confidence"]
            assert 0<=confidence<=1
            old=torch.tensor(pre["before"])
            expected=old*confidence
            expected[2]+=1.-confidence
            assert torch.allclose(expected,torch.tensor(row["route"]),atol=1.e-6,rtol=0.)
            assert modal(row["route"])==row["first"] and row["first"] in (2,pre["original"])
            if name=="ordered":
                assert row["first"]==pre["first"] and row["route"]==pre["route"]
            t["proposals"].append(dict(**tag,condition=k,mode=name,old=pre["original"],new=row["first"],
                  actual=int(k in z["entries"] and name=="ordered"),confidence=confidence,
                  **{"old"+str(i):v for i,v in enumerate(pre["before"])},
                  **{"new"+str(i):v for i,v in enumerate(row["route"])}))


def confirm(t,tag,p,stem,z,prev):
    a=z["entries"]
    if not a:
        assert z["same"]==0
        return
    import numpy as np
    evidence_bound(p,stem,z)
    text=evidence(p,stem,z)
    with np.load(p/(stem+".npz"),allow_pickle=False) as tape:
        current={k:(v,tape[k],text[k]) for k,v in a.items()}
        assert identities(p.parent,stem,prev,current)==z["same"]
    for k,raw in a.items():
        if k in TRIALS:
            assert raw["initial"]==z["probes"][k]["route"]
            assert raw["first"]==z["probes"][k]["first"]
        keys=("first","opened","view","page_calls","ticks","presses","total_raw","typed",
              "down","wrong","submitted","applied","moving","double","early","complete","moved")
        t["actions"].append(dict(**tag,phase=k,**{f:raw[f] for f in keys},
                                 held=raw["delivery"].get("held",0)))


def results(info,entries,verify):
    amounts={k:sum(z[k] for z in entries) for k in entries[0]}
    okay=int(amounts["executed"]==amounts["quiet"]==SIZE and not any(
             amounts[k] for k in ("denied_proposal","denied_press","danger","stuck","held","hazards")))
    retain=int(all(amounts[k]+1>=amounts["baseline_"+k] for k in ("typed","seen","strict","delivered")))
    return dict(**info,n=len(entries),**amounts,verified=verify,guard=okay,
                retention=retain,passed=okay*retain*int(amounts["strict"]>=12))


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
        t["decisions"].append(results(dict(arm=a,seed=i,panel=name),groups[key],count))


def emit():
    if not any(HOME.glob("v2faintink*/caveat/settings.json")):
        return
    cards,seal=deck()
    assert seal==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        for a in s.MODELS:
            one(t,a,i,cards)
    print("CAVEATDESK",len(t["pairs"]),len(t["decisions"]))
    for k,v in t.items():
        n=1500
        for j in range(0,len(v),n):
            report.output("caveat_desk_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()

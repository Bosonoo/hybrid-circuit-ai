"""QUARTET. Verify boundary states, exact output hashes and the three frozen endpoints."""
import sys
import torch
import math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from quartet_run import (EVENTS,COUNT,RECHECK,MODELS,expect,decide,
      material,digest,folder,settings,prev,sig,summarize,ENDS)

ROOT=report.DATA


def get(f):
    return report.read(f.relative_to(ROOT))


def certify(x,old,play,r):
    a=old["opened"]
    assert x["start"]==a["live"] and x["draw"]==a["position"]
    assert x["accepted"]==a["accepted"] and x["message"]==sig(r)
    assert set(x["events"])==set(EVENTS)
    k=a["item"]
    assert k<4 and (not a["accepted"] or k>=0)
    for ev,group in x["events"].items():
        assert group["after"]==old["events"][ev]["prior"]
        assert group["route"]==play[ev]["pause"]["signal"]["route"]
        assert len(group["rows"])==16
        for m,x0 in enumerate(group["rows"]):
            expect(x0,old,play,ev)
            assert x0["mask"]==m and x0["chosen"]==decide(x0["lights"])
            assert math.isfinite(x0["scale"])
            assert abs(sum(x0["lights"])-1)<1.e-5
            p=x0["evidence"]
            assert p["route"]==decide(p["menu"])
            assert 1<=p["length"]<=12 and (p["ended"] or p["length"]==12)
            grade=x0["grade"]
            corrected=ev=="change"
            target=(r["changed"]+ENDS[r["second"]] if corrected else
                    r["hero"]+ENDS[k] if a["accepted"] else "")
            assert grade["exact"]==int(bool(target and p["ended"] and p["text"]==sig(target)))
            assert grade["obsolete"]==int(bool(corrected and k>=0 and p["ended"] and
                                           p["text"]==sig(r["hero"]+ENDS[k])))
            assert grade["capped"]==1-p["ended"]
            assert grade["both"]==grade["action"]*grade["word"]
            assert not grade["exact"] or grade["both"]
            if m==0:
                assert x0["stimulus"]==group["after"]


def process(t,a,i,cases,stamp):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==settings(ROOT,a,i,stamp)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    src=prev.folder(ROOT,a,i)/"new"
    base=get(src/"choices.json")
    records=[]
    tag=dict(arm=a,seed=i)
    hashes=[]
    for j,r in enumerate(cases[:COUNT]):
        path=p/("case%02d.json"%j)
        if not path.exists():
            assert not (p/"result.json").exists()
            break
        source=src/path.name
        trial=get(path)
        assert trial["source"]==digest(source)==base["hashes"][j]
        prevrow=get(source)
        assert trial["setup"]==sig(cfg) and prevrow["case"]==sig(r)
        item=trial["record"]
        certify(item,prevrow["record"],base["outputs"][j],r)
        records.append(item)
        hashes.append(digest(path))
        t["starts"].append(dict(**tag,j=j,raw=trial["source"],proof=hashes[-1],sec=trial["seconds"],
              draw=item["draw"],initial=item["start"],accepted=item["accepted"]))
        for ev,z in item["events"].items():
            for step in z["rows"]:
                hist=step["evidence"]
                t["traces"].append(dict(**tag,j=j,event=ev,mask=step["mask"],before=step["stimulus"],
                   after=hist["state"],next_state=hist["future"],first=hist["first"],rng=hist["random"],
                   output=hist["text"],length=hist["length"],base=hist["route"],chosen=step["chosen"],
                   scale=step["scale"],**{"a"+str(k):v for k,v in enumerate(step["lights"])}))
    panels=summarize(records)
    for k,rows in panels.items():
        t[k].extend(dict(**tag,**r) for r in rows)
    if not (p/"result.json").exists():
        return
    assert get(p/"result.json")==dict(settings=sig(cfg),hashes=hashes,
                 aggregates=sig(panels),rows=panels["verdict"])
    replay=0
    if (p/"restart.json").exists():
        assert get(p/"restart.json")==dict(n=len(RECHECK),proof=digest(p/"result.json"))
        replay=len(RECHECK)
    t["proof"].append(dict(**tag,n=len(records),replay=replay,results=digest(p/"result.json")))


@torch.inference_mode()
def emit():
    if not any(ROOT.glob("v2quartet*/settings.json")):
        return
    cases,stamp=material(ROOT)
    t=defaultdict(list)
    for i in range(1,4):
        for a in MODELS:
            process(t,a,i,cases["new"],stamp)
    print("QUARTET",len(t["starts"]),len(t["proof"]))
    for k,rows in t.items():
        size=1300 if k=="traces" else 2000
        for j in range(0,len(rows),size):
            report.output("quartet_"+k+"_%02d.csv"%(1+j//size),rows[j:j+size])


if __name__=="__main__":
    emit()

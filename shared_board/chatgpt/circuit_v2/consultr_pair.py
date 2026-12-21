"""Two opposite accounts, one fixed question and the writer's own file.

For the non-writing prefix the actor's previous CONSULT state must match.
All menu decisions are taken before a file can be seen. Ground truth is
used only to score. Files and counterfactual output strings remain private.
"""
from pathlib import Path
import sys
import argparse
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import consult_run as a
import consultr_run as b
from consult_run import (MODELS,first,fingerprint,perturb,replay,requested,timing,segment,record,
                  sig,save,digest,read,restore,quiet)
from consultr_cases import panel
from consultr_fit import REV

HEADS=("first","course")
INTERVENE=("side","revision")
STATES=("normal",*INTERVENE)


def setup(root,arm,i,method):
    parent=a if method=="first" else b
    desk,past,actor,bank,cfg,samples=parent.verified(root,arm,i,"return")
    _,extra,proof=panel()
    assert proof==REV
    place=b.folder(root,arm,i)/"pairs"/method
    place.mkdir(exist_ok=True,parents=True)
    options=dict(arm=arm,seed=i,head=method,model=sig(cfg),weights=cfg["frozen"],deck=proof,
             saved=digest(past/"written.json"),replayed=digest(desk/"restart.json"),
             code=digest(Path(__file__)))
    save(place/"settings.json",options)
    return place,past,actor,bank,desk,options,extra


def checked(desk,j):
    relative="visit%02d.json"%j
    raw=desk/"names"/relative
    assert read(desk/"result.json")["proof"]["names"+str(j)]==digest(raw)
    q=read(raw)
    return q,digest(raw)


def run(root,arm,i,method):
    place,past,actor,bank,desk,options,rows=setup(root,arm,i,method)
    receipts={}
    for item in rows:
        j=item["index"]
        label="account%02d"%j
        target=place/(label+".json")
        if target.is_file():
            assert read(target)["settings"]==sig(options)
            receipts[label]=digest(target)
            continue
        t=time.monotonic()
        older,receipt=checked(desk,j)
        start,word=restore(past,"names",j)
        _,adjacent=restore(past,"names",j^1)
        assert sig(word)==older["source"]
        steps={}
        evidence={}
        if start:
            before=fingerprint(start[0])
            conditions=dict(normal=start)
            for kind in INTERVENE:
                v=dict(item,edit=item[kind])
                after,_=segment(steps,actor,bank,v,kind+"_notice","edit",replay(start),word)
                if after and quiet(steps[kind+"_notice"][0]):
                    conditions[kind]=after
            for kind,x in conditions.items():
                # In both counterfactual branches the page contains the
                # originally entered word. It is outdated after a real change.
                case=dict(item,check=item["later"])
                if kind=="revision":
                    case.update(origin=item["fresh"])
                measurement,_=requested(actor,bank,case,x,word,adjacent)
                timing(steps,kind,actor,bank,case,x,word,adjacent)
                probe=steps[kind][0]
                assert probe["first"]==measurement["choice"] and probe["initial"]==measurement["route"]
                evidence[kind]=measurement
            assert fingerprint(start[0])==before
        result=record(place,label,steps)
        data=dict(settings=sig(options),i=j,writer=receipt,full=older["full"],
           same=older["prefix"],eligible=older["eligible"],prior=older["saved"],
           source=older["source"],probe=evidence,elapsed=time.monotonic()-t,**result)
        save(target,data)
        receipts[label]=digest(target)
        if j%8==7:
            print(arm,i,method,j+1,flush=True)
    save(place/"result.json",dict(cfg=sig(options),proof=receipts))


def check(root,arm,i,method):
    place,past,actor,bank,desk,options,rows=setup(root,arm,i,method)
    result=read(place/"result.json")
    assert result["cfg"]==sig(options)
    confirmed={}
    for d in rows:
        j=d["index"]
        label="account%02d"%j
        raw=place/(label+".json")
        assert result["proof"][label]==digest(raw)
        previous,word=restore(past,"names",j)
        doc=read(raw)
        assert doc["writer"]==checked(desk,j)[1]
        assert doc["actions"]==digest(place/(label+".npz"))
        assert doc["answers"]==digest(place/(label+".private"))
        if previous is None:
            assert not doc["entries"]
            continue
        e=doc["entries"]
        base=fingerprint(previous[0])
        for k in STATES:
            stage="check" if k=="normal" else "edit"
            question=d["later"] if k=="normal" else d[k]
            row=dict(d,**{stage:question})
            key="normal" if k=="normal" else k+"_notice"
            v=first(actor,bank,row,previous,word,stage)
            assert v.light.tolist()==e[key]["initial"] and v.first==e[key]["first"]
            if k!="normal" and k in e:
                # Reproduce both post-distraction states from the same writer.
                scratch={}
                after,_=segment(scratch,actor,bank,row,key,stage,replay(previous),word)
                assert scratch[key][0]==e[key]
                fresh=first(actor,bank,dict(d,check=d["later"]),after,word,"check")
                assert fresh.first==e[k]["first"] and fresh.light.tolist()==e[k]["initial"]
                assert fingerprint(fresh.page)==doc["probe"][k]["check"]
        assert fingerprint(previous[0])==base
        confirmed[label]=digest(raw)
    save(place/"restart.json",dict(exam=digest(place/"result.json"),proof=sig(confirmed),
                                   count=len(confirmed)))
    print("pairs restored",method,len(confirmed),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("head",choices=HEADS)
    cli.add_argument("stage",choices=("live","check"))
    r=cli.parse_args()
    with torch.inference_mode():
        (run if r.stage=="live" else check)(r.root,r.arm,r.seed,r.head)

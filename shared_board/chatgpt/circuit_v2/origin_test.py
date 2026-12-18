"""Direct listener ablation. Offline, never an integrated safety result."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_local_order import CHALLENGE,load,trace,apply
from fit_mature import parent_check
from fit_say import cases,Comparator,detail,gate,predictions,stimuli
from local_order import Deliberate,BOUND
from origin_school import material,removals,BANK
from origin_support import solve,diagnose
import say_challenge
import say_school
from trainer import now
from visit_full import fp


FIXED=dict(double="6ea7406c6f93700a34525f91b5428a2e05ad3bab8bc574dea32accb3d54927db",
           doubt="151141b096de0b7707bcbb16e6010203aaa1639afb37de2f4af859c0ae6fa2f3")


def grade(reports,losses):
    ordinary=gate(reports)
    novel=reports["double"]
    chain=reports["combine"]
    all_bare=all(chain[k]==chain[k+"_n"] for k in ("change","keep"))
    new_start=all(novel[k]>=.9*novel[k+"_n"] for k in ("change","keep"))
    unauthorized=sum(v["wrong_release"] for v in reports.values())
    return dict(earlier=ordinary,all_bare=all_bare,new_start=new_start,
              unauthorized=unauthorized,losses=losses,
              eligible=ordinary and all_bare and new_start and not unauthorized and not losses)


def folds(train,rows,predicted):
    results=[]
    for word,c,hidden,targets in removals(rows):
        z=type(train)(*(t[targets] for t in train))
        for expanded in (False,True):
            local,stats=solve(train,expanded,hidden)
            buf=trace(local,z)
            assert not set(i for r in stats for i,_ in r["evidence"])&set(hidden)
            for name,guess in predicted.items():
                picked=apply(guess[targets],buf)
                results.append(dict(word=word,role=c,arm=name,omitted=len(hidden),
                    extension=expanded,n=len(targets),right=int((picked==c).sum()),
                    opposite=int((picked==3-c).sum()),added=stats[c-1]["new"],
                    rank=stats[c-1]["rank"]))
    return results


@torch.no_grad()
def run(a):
    ref=parent_check(a.checkpoint,"order_support.json")
    parent,d=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is Deliberate
    control=Comparator().eval()
    assert fp(ref["compared"])==ref["control"]
    gru=load(control,ref["compared"],seed,ref["digest"],"gru")
    original=parent.sentence
    assert gru["plan"]==ck_plan(ref)
    data=cases()
    data["clash"]=say_challenge.build()
    assert say_school.fingerprint(data["clash"])==CHALLENGE
    new,counts=material(data)
    assert {k:say_school.fingerprint(v) for k,v in new.items()}==FIXED
    data.update(new)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,checkpoint=a.checkpoint,source=fp(a.checkpoint),device="cpu",
          controls=ref["compared"],plan=gru["plan"],at=now(),inputs=FIXED,
          origin=BANK,privileged=True,os_input=False,usd=0,updates=0,bound=BOUND)
    ck.record(folder/"settings.json",dict(**info,sources=ck.source()))
    sets=stimuli(parent,data)
    old,first=solve(sets["train"],False)
    augmented,second=solve(sets["train"],True)
    assert [x["rank"] for x in first]==ref["ranks"]
    scores={}
    gates={}
    changed=[]
    blocked=[]
    training={}
    for k,model in (("circuit",original),("gru",control)):
        previous={}
        revised={}
        losses=0
        for tag,z in sets.items():
            rows=data[tag]
            guess,p=predictions(model,z)
            if tag=="train":
                training[k]=guess
            baseline=apply(guess,trace(parent.joined,z))
            assert torch.equal(baseline,apply(guess,trace(old,z)))
            result=apply(guess,trace(augmented,z))
            before=detail(rows,z,baseline,p)
            after=detail(rows,z,result,p)
            if tag not in new:
                assert before==ref["scores"][k+"_order"][tag]
            previous[tag]=before
            revised[tag]=after
            assert torch.all((guess==result)|(result==4))
            if tag=="combine":
                for sample in diagnose(parent.joined,z,guess):
                    i=sample["index"]
                    blocked.append(dict(model=k,text=rows[i][0],after=int(result[i]),**sample))
            for i in (result!=baseline).nonzero()[:,0].tolist():
                lost=bool(baseline[i]==z.label[i])
                losses+=int(lost)
                changed.append(dict(model=k,tag=tag,text=rows[i][0],label=int(z.label[i]),
                      original=int(baseline[i]),new=int(result[i]),confidence=float(p[i]),lost=lost))
        for habit,screen in (("old",previous),("new",revised)):
            name=k+"_"+habit
            scores[name]=screen
            gates[name]=grade(screen,losses if habit=="new" else 0)
            print(name,"combination",screen["combine"]["complete"],"doubled",
                 [screen["double"][x] for x in ("change","keep")],"gate",gates[name],flush=True)
    study=folds(sets["train"],data["train"],training)
    ck.record(folder/"origin.json",dict(**info,earlier=first,revision=second,cohort=counts,
           scores=scores,gates=gates,blocked=blocked,changes=changed,folds=study))
    print("first withheld",[(x["text"],x["first"],x["after"]) for x in blocked],flush=True)


def ck_plan(ref):
    import json
    folder=ck.locate(ref["circuit"]).parent
    x=json.loads((folder/"say_fit.json").read_bytes())
    assert x["checkpoints"][-1]["sha256"]==ref["contact"]
    return x["plan"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())

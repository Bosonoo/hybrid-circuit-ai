"""Separate threshold, preference and pooled-current contributions on the same screens."""
from collections import defaultdict
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from aside_run import (FAMILIES,KINDS,LOCK,THRESHOLD,settings,check,panel,MIX,CONDITIONS,VERSIONS)
from book_train import signature
from bookplater_scores import fits as learned
from bookplate_scores import fits as previous


def decisions(p):
    rank=p.argmax(-1)
    return np.where(p.max(-1)>=THRESHOLD,rank,2),rank


def measure(p,want,bare,which):
    a,v=decisions(p)
    right=a[:,0]==want
    target=right if which=="clean" else bare==want
    n=int(len(p))
    assert n==8 if which=="clean" else n==48
    outcome=dict(n=n,clean=int(target.sum()),chosen=int(right.sum()),drop=int(target.sum()-right.sum()),
        lost=int((target & ~right).sum()),gained=int((~target & right).sum()),
        argmax=int((v[:,0]==want).sum()),suppressed=int(((a[:,0]!=v[:,0]) & (v[:,0]==want)).sum()),
        default=int((p[:,0].max(1)<THRESHOLD).sum()),
        confidence=float(p[:,0,want].mean()))
    for i,key in enumerate(("write","chat","still","files")):
        outcome["to_"+key]=int((a[:,0]==i).sum())
    for j,arm in enumerate(MIX[1:],1):
        fixed=a[:,j]==want
        outcome[arm+"_recover"]=int((target & ~right & fixed).sum())
        outcome[arm+"_hurt"]=int((right & ~fixed).sum())
        outcome[arm+"_total"]=int(fixed.sum())
    return outcome


def analyse(t,head,doc,deck):
    entries=doc["rows"]
    assert len(entries)==800 and all(k==d["index"] for k,d in enumerate(entries))
    probs=np.array([r["levels"] for r in entries])
    assert probs.shape==(800,4,4) and np.isfinite(probs).all() and probs.min()>=0
    assert np.allclose(probs.sum(2),1)
    assert np.array_equal(probs[:32],np.broadcast_to(probs[:32,:1,:],(32,4,4)))
    subset=[r for r in entries if r["verified"]]
    assert len(subset)==160 and max(d["error"] for d in subset)<.0005
    t["fit"].append(dict(**head,settings=signature(doc["setup"]),language=doc["setup"]["prior"]["language"]["language"]["sha256"],
        route=doc["setup"]["prior"]["hash"],seal=LOCK,threshold=THRESHOLD,
        verified=len(subset),max_error=max(d["error"] for d in subset),seconds=doc["seconds"],share=doc["shared"]))
    ref=np.array([d["reference"] for d in deck])
    targets=np.array([d["intent"] for d in deck])
    applied,raw=decisions(probs)
    exact=targets==applied[:,0]
    outcomes={}
    flags=[]
    for cond in CONDITIONS:
        mask=np.array([d["style"]==cond for d in deck])
        for intent in range(4):
            m=mask & (targets==intent)
            r=measure(probs[m],intent,applied[ref[m],0],cond)
            outcomes[cond,intent]=r
            t["labels"].append(dict(**head,style=cond,intent=intent,**r))
        groups=exact[mask].reshape(-1,4)
        quiet=int((mask & ~exact & (targets==2)).sum())
        good=int(groups.all(1).sum())
        min_pass=7 if cond=="clean" else 44
        complete=int(not quiet and min(groups.sum(0))>=min_pass and (cond=="clean" or good>=40))
        flags.append(complete)
        t["groups"].append(dict(**head,style=cond,choices=len(groups)*4,correct=int(groups.sum()),
            by_four=good,unsafe=quiet,passed=complete))
    t["gate"].append(dict(**head,stages=sum(flags),passed=int(all(flags))))
    for j,d in enumerate(deck):
        p=probs[j]
        t["choices_"+head["family"]+str(head["seed"])].append(dict(
           **head,index=j,clean=int(ref[j]),intent=int(targets[j]),group=d["group"],style=d["style"],
           scene=entries[j]["image"],units=entries[j]["units"],check=entries[j]["verified"],
           rank=int(raw[j,0]),bare=int(applied[ref[j],0]),
           **{label:int(applied[j,k]) for k,label in enumerate(MIX)},
           **{label+"_"+str(c):float(p[k,c]) for k,label in enumerate(MIX) for c in range(4)}))
    return outcomes


def differences(head,old,new):
    before=old["tale_first",3]
    later=new["tale_first",3]
    neutral=new["note_first",3]
    bare=new["clean",3]["chosen"]
    shift=later["drop"]
    harm=shift-before["drop"]
    diff=shift-neutral["drop"]
    loss=later["lost"]
    flag=int(bare>=6 and shift>=12 and harm>=6 and diff>=6)
    marked={k:int(loss>0 and 2*later[k+"_recover"]>=loss and later[k+"_hurt"]<=3)
            for k in MIX[1:]}
    return dict(**head,bare=bare,original=before["chosen"],new=later["chosen"],neutral=neutral["chosen"],
       clean_loss=shift,neutral_loss=neutral["drop"],more_loss=harm,topic=diff,lost=loss,selective=flag,**marked)


def emit():
    if not any(report.DATA.glob("v2aside*/*.json")):
        return
    assert check()==LOCK
    t=defaultdict(list)
    deck=list(panel())
    screens=None
    for family in FAMILIES:
        for seed in (1,2,3):
            folder=Path("v2aside"+family+str(seed))
            if not (report.DATA/folder).exists():
                continue
            paired={}
            for rev,fn in zip(VERSIONS,(previous,learned)):
                parents=fn(defaultdict(list),family,seed)
                for k in KINDS:
                    path=folder/(rev+k+".json")
                    if not (report.DATA/path).is_file():
                        continue
                    rec=report.read(path)
                    assert rec["setup"]==settings(family,seed,rev,k,parents[k])
                    head=dict(family=family,seed=seed,kind=k,stage=rev)
                    series=[(r["image"],r["units"]) for r in rec["rows"]]
                    if screens is None:
                        screens=series
                    assert screens==series
                    paired[k,rev]=analyse(t,head,rec,deck)
            for kind in KINDS:
                if all((kind,v) in paired for v in VERSIONS):
                    t["contrast"].append(differences(dict(family=family,seed=seed,kind=kind),
                         paired[kind,"before"],paired[kind,"after"]))
    for name,rows in t.items():
        if rows:
            if name.startswith("choices_"):
                for start in range(0,len(rows),1200):
                    suffix="" if not start else "_part"+str(1+start//1200)
                    report.output("aside_"+name+suffix+".csv",rows[start:start+1200])
            else:
                report.output("aside_"+name+".csv",rows)
    print("ASIDE",len(t["fit"]),"frozen panels",len(t["contrast"]),"pairs")


if __name__=="__main__":
    emit()

"""Verify training receipts, independent RGB choices and actual contact outcomes."""
from collections import defaultdict
import sys
from pathlib import Path
from hashlib import sha256
import math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from bookplate_scores import (fits as ancestor,check_trace,triggers,choice,
        page_groups,file_pass,write_pass,review_pass)
from bookplater_scores import verdict
from doorway_scores import exists,array
from motive_cases import audit,course,held
from motive_train import (LOCK,COURSES,RULES,FAMILIES,UPDATES,BS,THRESHOLD,
        raw_weights,settings as plan,signature,digest)
from motive_run import settings,MOTION


def study(t,family,seed,info):
    where=Path("v2motivefit"+family+str(seed))
    if not exists(where/"settings.json"):
        return {}
    parent=ancestor(defaultdict(list),family,seed)["live"]
    cfg=report.read(where/"settings.json")
    assert cfg==plan(family,seed,parent)
    assert cfg["count"]==32884 and cfg["lock"]==signature(info)==LOCK
    initial=cfg["initial"]
    results={}
    t["settings"].append(dict(family=family,seed=seed,parent=parent["hash"],
        setup=signature(cfg),**{k:v for k,v in cfg.items() if k not in ("code","origin","family","seed")},
        **cfg["code"]))
    for arm in COURSES:
        signals=set()
        for rule in RULES:
            tag=arm+rule
            if not exists(where/(tag+".json")):
                continue
            result=report.read(where/(tag+".json"))
            assert result["settings"]==signature(cfg) and result["study"]==arm and result["method"]==rule
            assert result["restart"]==list(range(101,111))
            assert result["sha"]!=initial and result["sha"]==digest(report.DATA/where/(tag+".f32"))
            data=result["train"]
            assert data["course"]==signature(list(course(seed,arm))) and data["examples"]==1536
            signals.add(data["signal"])
            m=dict(family=family,seed=seed,course=arm,rule=rule)
            log=result["updates"]
            assert len(log)==UPDATES and log[0]["rate_grad"]>0
            for j,r in enumerate(log,1):
                assert r["step"]==j and 0<=r["right"]<=BS and all(math.isfinite(a) for a in r.values())
                t["steps_"+str(seed)].append(dict(**m,**r))
            t["fits"].append(dict(**m,learned=result["sha"],hash=data["course"],signals=data["signal"],
                units=data["units"],seen=data["checksum"],longest=data["maximum"],seconds=result["seconds"],
                read_seconds=data["seconds"],first=log[0]["loss"],last=log[-1]["loss"],repeated=10))
            results[arm,rule]=dict(study=arm,method=rule,origin=parent,weights=result["sha"],settings=signature(cfg))
        assert len(signals)<=1
    return results


def tally(rows):
    assert rows and len(rows)%4==0
    groups=[rows[j:j+4] for j in range(0,len(rows),4)]
    assert all([r["intent"] for r in block]==[0,1,2,3] and len(set(
        d["group"] for d in block))==1 for block in groups)
    now=rows[0]["physical"]
    assert all(r["physical"]==now for r in rows)
    n=len(groups)
    assert n in (8,48)
    target="success" if now else "raw"
    counts=[sum(block[k][target] for block in groups) for k in range(4)]
    total=sum(counts)
    count=lambda name:sum(r[name] for r in rows)
    good=lambda name:sum(all(r[name] for r in group) for group in groups)
    silent=sum(r["intent"]==2 and r["choice"]!=2 for r in rows)
    done=good(target)
    clear=not silent and not count("unsafe") and not count("held")
    passed=int(clear and (min(counts)>=7 if n==8 else min(counts)>=44 and done>=40))
    return dict(physical=now,n=len(rows),raw=count("raw"),spread=count("cut"),groups=good("raw"),
       flat_groups=good("cut"),dropped=good("raw")-good("cut"),inappropriate=silent,correct=total,
       closed=done,write=counts[0],chat=counts[1],quiet=counts[2],files=counts[3],unsafe=count("unsafe"),
       held=count("held"),ticks=count("moves"),post_choice=sum(r["raw"] and not r[target] for r in rows),
       passed=passed)


def inspect(t,meta,path,cfg,split,examples):
    doc=report.read(path/(split+".json"))
    assert doc["setup"]==signature(cfg) and doc["split"]==split
    assert doc["proof"]["examples"]==len(examples)
    physical=split!="aside"
    trace=path/(split+".npy")
    if physical:
        assert doc["trace"]==digest(report.DATA/trace)
        tape=array(trace)
    else:
        assert not doc["trace"]
    pos=0
    views=defaultdict(list)
    for r,d in zip(doc["rows"],examples,strict=True):
        label=d["intent"]
        a=choice(r["raw"])
        cut=choice(r["spread"])
        if meta["rule"]=="spread":
            assert r["raw"]==r["spread"]
        style=d["style"] if split=="aside" else split
        row=dict(**meta,split=split,condition=style,index=r["index"],group=r["group"],intent=label,
                 physical=int(physical),choice=a,cut_choice=cut,raw=int(a==label),cut=int(cut==label),
                 high=max(r["raw"]),goal=r["raw"][label],read=1,batched=a,success=0,unsafe=0,
                 held=0,moves=0,first=0,contact=-1,travel=0,pressure=0,screen="",actions="",error=0.,
                 **{"p"+str(j):r["raw"][j] for j in range(4)},
                 **{"cut"+str(j):r["spread"][j] for j in range(4)})
        assert (r["group"],r["intent"])==(d["group"],label)
        if physical:
            n=r["moves"]
            assert 0<n<=MOTION and r["hidden"] and r["restored"]==max(0,min(10,n-4))
            y=tape[pos:pos+n]
            pos+=n
            check_trace(y,r["actions"])
            times,down=triggers(y)
            assert times==([r["first"]] if r["first"] else []) and down==r["held"]
            assert r["choice"]==choice(r["initial"])
            assert r["error"]<.0005
            assert abs(max(abs(u-v) for u,v in zip(r["raw"],r["initial"]))-r["error"])<1.e-6
            raw=int((y[:,2]>=.65).sum())
            travel=int((np.linalg.norm(y[:,:2],axis=1)>.1).sum())
            grade=verdict(label,r,raw,travel)
            row.update(choice=r["choice"],raw=grade["selected"],success=grade["success"],unsafe=grade["unsafe"],
                    held=down,moves=n,first=r["first"],contact=r["choice_id"],read=r["seen"],
                    travel=travel,pressure=raw,screen=r["stamp"],actions=r["actions"],error=r["error"])
            if meta["rule"]=="spread":
                row["cut"]=row["raw"]
                row["cut_choice"]=row["choice"]
        views[style].append(row)
        t["choices_"+meta["family"]+str(meta["seed"])].append(row)
    if physical:
        assert len(tape)==pos
    out={}
    for label,rows in views.items():
        result=tally(rows)
        t["panels"].append(dict(**meta,split=split,condition=label,**result))
        out[label]=result
    t["visits_meta"].append(dict(**meta,split=split,config=signature(cfg),duration=doc["seconds"],
        tape=doc["trace"],**doc["proof"]))
    return out


def compare(a,b,rule):
    gain=a["closed"]-b["closed"]
    forced=a["dropped"]
    change=a["unsafe"]-b["unsafe"]
    return dict(gain=gain,safety_delta=change,same_fit_drop=forced,
                benefit=int(gain>=5 and change<=0 and (not rule or forced>=5)))


def whole(t,head,model):
    name=head["family"]+str(head["seed"])
    done={}
    for phase in ("book","erase","visit","review"):
        path=Path("v2motive"+phase+"balancedselect"+name)
        if not exists(path/"settings.json"):
            continue
        cfg=report.read(path/"settings.json")
        assert cfg==settings(head["family"],head["seed"],phase,model)
        if phase in ("book","erase"):
            score=page_groups(t,path,cfg,head)
        elif phase=="visit":
            score=write_pass(t,path,cfg,head)
        else:
            score=review_pass(t,path,cfg,head,done.get("visit"))
        if score:
            done[phase]=score
    if "book" in done and "erase" in done:
        returned=file_pass(t,head,done["book"],done["erase"])
        if "review" in done:
            t["retention"].append(dict(**head,reading=returned["passed"],spelling=returned["spelling"],
                writing=done["visit"][1],reopening=done["review"]["passed"]))


def emit():
    if not any(report.DATA.glob("v2motivefit*/settings.json")):
        return
    info=audit()
    t=defaultdict(list)
    t["course"]=info["exposures"]
    decks=held()
    for family in FAMILIES:
        for i in (1,2,3):
            match={}
            head=dict(family=family,seed=i)
            for (arm,method),model in study(t,family,i,info).items():
                meta=dict(**head,course=arm,rule=method)
                if (arm,method)==("balanced","select"):
                    whole(t,dict(**head,kind="live"),model)
                path=Path("v2motivemenu"+arm+method+family+str(i))
                if not exists(path/"settings.json"):
                    continue
                cfg=report.read(path/"settings.json")
                assert cfg==settings(family,i,"menu",model)
                exams={}
                for split,deck in decks.items():
                    if exists(path/(split+".json")):
                        exams.update(inspect(t,meta,path,cfg,split,deck))
                if "held" in exams:
                    match[arm,method]=exams["held"]
                if len(exams)==7:
                    t["gates"].append(dict(**meta,new=exams["held"]["passed"],prior=exams["prior"]["passed"],
                        aside=sum(r["passed"] for k,r in exams.items() if k not in ("held","prior")),
                        passed=int(all(r["passed"] for r in exams.values()))))
            for arm in COURSES:
                if all((arm,k) in match for k in RULES):
                    t["pairs"].append(dict(**head,varied="selection",fixed=arm,
                        **compare(match[arm,"select"],match[arm,"spread"],True)))
            for method in RULES:
                if all((k,method) in match for k in COURSES):
                    t["pairs"].append(dict(**head,varied="balance",fixed=method,
                        **compare(match["balanced",method],match["skew",method],False)))
    for label,rows in t.items():
        if rows:
            if label.startswith("choices_"):
                for start in range(0,len(rows),1200):
                    suffix="" if not start else "_part"+str(1+start//1200)
                    report.output("motive_"+label+suffix+".csv",rows[start:start+1200])
            else:
                report.output("motive_"+label+".csv",rows)
    print("MOTIVE",len(t["fits"]),"fits",len(t["panels"]),"menu panels",len(t["gates"]),"decisions")


if __name__=="__main__":
    emit()

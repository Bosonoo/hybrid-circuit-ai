"""PAPERTRAIL. Every scheduled account counts even when the old opening failed."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from papertrail_run import (settings,folder,parent,BRANCHES,PANELS,SIZE,VERSIONS,
                             correct,flow,viewed,sig,digest,evidence)
from hesitater_cases import prepare
from hesitater_fit import LOCK
import selfread_scores as s
from selfread_scores import fetch

HOME=report.DATA


def one(role,r,probe,controls,opened):
    goal=r["origin"] if role=="side" else r["fresh"]
    old=r["origin"]
    live=controls.get(role)
    notice=role+"_notice"
    silent=flow(controls,notice)
    before=opened*silent
    assert bool(probe)==bool(live)
    correct_now=before*correct(controls,role,goal,1)
    stale=int(role=="revision" and before and correct(controls,role,old,1))
    out=dict(silent=silent,entered=int(bool(live)),eligible=before,
             correct=correct_now,stale=stale,looked=viewed(live),start=-1)
    if live:
        assert probe["route"]==live["initial"] and probe["choice"]==live["first"]
        assert probe["image"]==live["visible"]
        out["start"]=probe["choice"]
    out["direct_visit"]=int(bool(live and out["start"]==1 and not live["page_calls"]))
    for u in ("direct","offered"):
        word=probe.get(u,{})
        if word:
            assert word["exact"]==int(word["stop"] and word["answer"]==sig(goal))
        out[u]=before*word.get("exact",0)
        out[u+"_old"]=int(bool(before and word.get("stop") and word["answer"]==sig(old)))
        out[u+"_lower"]=word.get("least",0.)
    out["confidence"]=probe.get("confidence",-1)
    out["source"]=probe.get("source",{}).get("choice",-1)
    out["proposal"]=int(bool(out["direct"] and out["start"]==1 or
                             out["offered"] and out["start"]==3))
    return out


def compare(a,b):
    complete=a["correct"]*b["correct"]
    proper=a["looked"]*b["direct_visit"]
    delivered=complete*proper
    selective=a["offered"]*(1-a["direct"])*b["direct"]*(1-b["offered"])
    eligible=a["eligible"]*b["eligible"]
    routed=eligible*int(a["start"]==3 and b["start"]==1)
    assert delivered<=routed
    return dict(ready=eligible,routed=routed,proper=proper*eligible,complete=complete,
          delivered=delivered,proposed=a["proposal"]*b["proposal"],unique=selective,
          strict=selective*delivered,
          direct=a["direct"]*b["direct"],file=a["offered"]*b["offered"],
          repaired=a["correct"]*a["looked"]*(1-a["direct"]),
          saved=b["correct"]*b["direct_visit"]*(1-b["offered"]),
          stale=b["stale"],would_be_stale=b["offered_old"],
          source=routed*int(a["source"]==1 and b["source"]==3),
          readiness=routed*int(a["confidence"]==1 and b["confidence"]==3),
          consulted_side=eligible*a["looked"],consulted_revision=eligible*b["looked"])


def decision(total):
    r=total
    difference=r["delivered"]-max(r["direct"],r["file"])
    quality=int(r["delivered"]>=18 and difference>=4 and r["unique"]>=12 and
        4*r["strict"]>=3*r["unique"] and not(r["early"]+r["edits"]+r["stuck"]))
    effect=int(r["routed"]>0 and 3*r["source"]>=2*r["routed"] and 3*r["readiness"]<=r["routed"])
    return dict(**r,difference=difference,quality=quality,effect=effect,passed=quality*effect)


def account(t,meta,config,path,marks,src,r,j):
    data=fetch(path)
    assert data["j"]==j
    assert data["setting"]==sig([config,marks,meta["panel"],meta["variant"],j])
    assert marks["starts"][j]==data["opener"] and marks["controls"][str(j)]==data["control"]
    logs={}
    for k,label in (("open","opener"),("safety","control")):
        stem=k+"%02d"%j
        q=src/(stem+".json")
        assert digest(q)==data[label]
        x=fetch(q)
        evidence(src,stem,x)
        logs.update(x["entries"])
    ok=flow(logs,"intro")*correct(logs,"write",r["origin"])
    assert ok==data["opening"]
    tag=dict(**meta,j=j)
    results=[]
    evidence0=data["answers"]
    if len(evidence0)==2:
        assert evidence0["side"]["image"]==evidence0["revision"]["image"]
    for role in BRANCHES:
        probe=evidence0.get(role,{})
        z=one(role,r,probe,logs,ok)
        results.append(z)
        t["answers"].append(dict(**tag,role=role,**z,image=probe.get("image","")))
        if probe and "source" in probe:
            w=probe["source"]
            assert w["sham"]==w["baseline"]==probe["choice"]
            t["swaps"].append(dict(**tag,role=role,lower=w["lower"],initial=w["baseline"],
              source=w["choice"],readiness=probe["confidence"],
              **{prefix+str(k):n for prefix,values in (("original",probe["route"]),
                 ("new",w["probability"]),("signals",probe["adjusted"])) for k,n in enumerate(values)}))
    active=("intro","write","side","revision","side_notice","revision_notice")
    rows=[logs[k] for k in active if k in logs]
    stats=compare(*results)
    stats.update(opening=ok,n=1,
        early=sum(int(x["early"]>0) for x in rows)+sum(int(bool(logs[k]["total_raw"]))
                   for k in ("intro","side_notice","revision_notice") if k in logs),
        edits=sum(int(x["wrong"] or x["opened"]==0 or 0 in x["buttons"])
                  for k,x in logs.items() if k in active and k!="write"),
        stuck=sum(int(x["down"]) for x in rows))
    t["pairs"].append(dict(**tag,**stats,control=data["control"],evidence=digest(path)))
    return stats


def inspect(t,arm,i,exams):
    loc=folder(HOME,arm,i)
    parent0=parent(HOME,arm,i)
    if not (loc/"settings.json").is_file():
        return
    config=fetch(loc/"settings.json")
    assert config==settings(parent0,arm,i)
    t["config"].append(dict(**{k:z for k,z in config.items() if k!="code"},**config["code"]))
    files={}
    complete={}
    for panel in PANELS:
        source=parent0/panel
        master=fetch(source/"result.json")
        assert digest(source/"result.json")==fetch(parent0/"evaluated.json")[panel]
        for v in VERSIONS:
            tag=dict(arm=arm,seed=i,panel=panel,variant=v)
            marks=master["openings"][v]
            totals=[]
            for j,r in enumerate(exams[panel]):
                key=panel+"_"+v+"/%02d.json"%j
                if not (loc/key).exists():
                    continue
                totals.append(account(t,tag,config,loc/key,marks,source/v,r,j))
                files[key]=digest(loc/key)
            if len(totals)==SIZE:
                stats=decision({k:sum(r[k] for r in totals) for k in totals[0]})
                t["decisions"].append(dict(**tag,**stats))
                complete[panel,v]=stats
    if not (loc/"result.json").is_file():
        return
    assert fetch(loc/"result.json")==dict(config=sig(config),files=files)
    assert len(files)==len(VERSIONS)*len(PANELS)*SIZE
    for v in VERSIONS:
        old,new=[complete[k,v] for k in PANELS]
        t["joint"].append(dict(arm=arm,seed=i,variant=v,
           earlier=old["delivered"],fresh=new["delivered"],
           passed=old["passed"]*new["passed"],
           prediction=int(old["delivered"]>=10 and new["delivered"]<18 and
                       old["source"]+new["source"]>old["readiness"]+new["readiness"])))


def emit():
    _,exams,k=prepare()
    assert k==LOCK
    t=defaultdict(list)
    for a in s.MODELS:
        for i in (1,2,3):
            inspect(t,a,i,exams)
    print("PAPERTRAIL",len(t["pairs"]),len(t["decisions"]),len(t["joint"]))
    for name,rows in t.items():
        for n in range(0,len(rows),850):
            report.output("papertrail_"+name+"_%02d.csv"%(1+n//850),rows[n:n+850])


if __name__=="__main__":
    emit()

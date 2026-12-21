"""STEWARD. Count full sets of opposite instructions and verify retained responses."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from steward_run import (schedule,settings,folder,MODELS,MODES,VIEWS,CAP,OTHER,HELD_N,
                          directory,signature,digest,create,SEAL,TESTS,ARCHIVE)
from steward_fit import UPDATES,proof,order
from rollcall_cases import alphabet
import report

ROOT=report.DATA


def fetch(path):
    return report.read(path.relative_to(ROOT))


def summarize(g):
    return dict(n=len(g),correct=sum(x["correct"] for x in g),
                parent=sum(x["parent"] for x in g),original=sum(x["original"] for x in g),
                same=sum(x["same"] for x in g),sent=sum(x["ended"] for x in g),
                masked=sum(x["masked"] for x in g),open=sum(x["active"] for x in g),
                tokens=sum(x["n"] for x in g))


def complete(g):
    assert len(g)==HELD_N*8
    u=[g[j::8] for j in range(8)]
    return dict(full=sum(all(x["correct"] for x in bundle) for bundle in zip(*u,strict=True)),
        apply=sum(x["correct"] for x in u[0]),discuss=sum(x["correct"] for x in u[2]),
        adopted=sum(x["replacement"] for x in u[2]),retired=sum(x["correct"] for x in u[4]),
        free=sum(x["correct"] for x in u[6]),collateral=sum(not x["correct"] for x in g[1::2]),
        original_both=sum(a["correct"] and b["correct"] for a,b in zip(u[0],u[2],strict=True)),
        codes_both=sum(a["correct"] and b["correct"] for a,b in zip(u[4],u[6],strict=True)))


def entry(codec,msg,trial,parent,original,reference):
    ids=msg["ids"]
    end=ids[-1]==3
    text=codec.decode([x-8 for x in (ids[:-1] if end else ids)])
    assert len(msg["prob"])==len(ids) and 0<=msg["blocked"]<=len(ids)
    assert all(math.isfinite(p) and 0<=p<=1. for p in msg["prob"])
    assert all(x>=8 for x in ids[:-1] if end) and 3 not in ids[:-1]
    assert 0<=msg["opening"]<=1.
    return dict(correct=int(end and bool(trial["target"]) and text==trial["target"]),
        n=len(ids),ended=int(end),masked=msg["blocked"],active=int(msg["opening"]>=.5),
        open_level=msg["opening"],confidence=msg["prob"][0],
        replacement=int(end and text==trial.get("offer",None)),
        former=int(end and text==trial.get("before",None)),none=int(end and text=="none"),
        any_choice=int(end and text=="any"),parent=int(ids==parent["ids"]),
        original=int(ids==original["ids"]),same=int(ids==reference["ids"]),reply=signature(ids))


def ruling(g,name):
    row=g[name,"reworded"]
    a,b=(g[k,"reworded"] for k in ("plain","blind"))
    plain=row["full"]-a["full"]
    blind=row["full"]-b["full"]
    shuffle=row["full"]-g["rotate","reworded"]["full"]
    more=row["adopted"]-min(a["adopted"],b["adopted"])
    missed=max(a["apply"],b["apply"])-row["apply"]
    new=g[name,"absent"]
    recent=sum(g[name,k]["correct"] for k in ARCHIVE[:3])
    delayed=recent-sum(g["original",k]["correct"] for k in ARCHIVE[:3])
    edits=g[name,"change"]["sets"]
    d=edits-g["original","change"]["sets"]
    drift=g[name,"other"]["n"]-g[name,"other"]["original"]
    qualified=int(name=="row" and min(plain,blind)>=3 and shuffle>=2 and
                 max(more,missed)<=1 and min(delayed,d)>=-2 and drift<=2)
    skill=int(all(s["full"]>=20 and s["adopted"]==0 and s["apply"]>=22 for s in (new,row)))
    return dict(view=name,known=g[name,"known"]["full"],changed=row["full"],absent=new["full"],
            extra_plain=plain,extra_blind=blind,extra_rotate=shuffle,more=more,missed=missed,
            delayed=recent,delayed_net=delayed,corrections=edits,correction_net=d,drift=drift,
            forecast=int(row["full"]<12 and min(plain,blind)<=2),
            lost_forecast=int(row["correct"]>new["correct"]),mechanism=qualified,skill=skill)


def review(t,where,tag,cfg,seal):
    p=where/"lesson.json"
    if not p.is_file():
        return
    record=fetch(p)
    assert record["course"]==seal and record["cfg"]==signature(cfg)
    receipt=record["receipt"]
    t["lessons"].append(dict(**tag,elapsed=record["elapsed"],proof=digest(p),
               **{k:v for k,v in receipt.items() if not isinstance(v,(list,dict))}))
    jobs={"original":cfg["origin"]}
    for m in MODES:
        root=where/m
        if not (root/"result.json").exists():
            continue
        final=fetch(root/"result.json")
        log=fetch(root/"training.json")
        assert final["config"]==signature(cfg) and final["mode"]==m
        assert final["trace"]==digest(root/"training.json") and final["ten"]==signature(log[100:110])
        assert final["weights"]==digest(root/"finish.f32")==log[-1]["weights"]
        assert final["steps"]==len(log)==UPDATES and final["zero"]==0
        assert final["checkpoint"]==digest(root/"at100.pt")
        for j,r in enumerate(log,1):
            assert r["step"]==j and all(math.isfinite(r[k]) for k in ("loss","norm","spell","switch"))
            t["training"].append(dict(**tag,mode=m,**{k:v for k,v in r.items() if k!="audit"}))
            for key,num in sorted(r["audit"].items()):
                t["gradients"].append(dict(**tag,mode=m,step=j,term=key,norm=num))
        t["fits"].append(dict(**tag,**final))
        jobs[m]=final["weights"]
    if not (where/"trained.json").is_file():
        return
    assert fetch(where/"trained.json")==dict(config=signature(cfg),lesson=digest(p),
           runs={m:digest(where/m/"result.json") for m in MODES})
    jobs["rotate"]=jobs["row"]
    return jobs


def evaluate(t,loc,tag,anchors,panels,codec,previous):
    assert fetch(loc/"settings.json")==anchors
    sheets={}
    scores={}
    for panel,cases in panels.items():
        p=loc/(panel+".json")
        if not p.exists():
            continue
        f=loc/(panel+".private")
        info=fetch(p)
        assert info["settings"]==signature(anchors) and info["values"]==digest(f)
        assert info["cases"]==len(cases) and info["panel"]==panel
        sheets[panel]=digest(p)
        t["checks"].append(dict(**tag,**info))
        data=json.loads(f.read_bytes())
        if panel in ARCHIVE:
            assert all(x["original"]==y["local"] and x["parent"]==y["parent"]
                       for x,y in zip(data,previous[panel],strict=True))
        for view in VIEWS:
            head=dict(**tag,view=view,panel=panel)
            group=[]
            for j,(rec,case) in enumerate(zip(data,cases,strict=True)):
                assert set(rec)=={"parent",*VIEWS}
                obs=entry(codec,rec[view],case,rec["parent"],rec["original"],rec["plain"])
                assert obs["n"]<=(OTHER if panel=="other" else CAP)
                if not obs["ended"]:
                    assert obs["n"]==(OTHER if panel=="other" else CAP)
                t["replies"].append(dict(**head,j=j,field=case["field"],trial=case["trial"],
                      command=case.get("command",-1),side=case.get("side",-1),
                      codes=case.get("codes",-1),**obs))
                group.append(obs)
            result=summarize(group)
            t["panels"].append(dict(**head,**result))
            if panel in TESTS:
                result.update(complete(group))
                t["sets"].append(dict(**head,**result))
                for part in range(8):
                    q=group[part::8]
                    t["components"].append(dict(**head,command=part//2,side=part%2,
                        offered=sum(x["replacement"] for x in q),former=sum(x["former"] for x in q),
                        none=sum(x["none"] for x in q),any_choice=sum(x["any_choice"] for x in q),
                        **summarize(q)))
            if panel=="change":
                result["sets"]=sum(all(x["correct"] for x in group[k:k+4]) for k in range(0,len(group),4))
            scores[view,panel]=result
    if not (loc/"result.json").exists():
        return
    assert set(sheets)==set(panels)
    output=fetch(loc/"result.json")
    assert output["cfg"]==signature(anchors) and output["proof"]==sheets
    docs=fetch(loc/"replay.json")
    assert output["replay"]==digest(loc/"replay.json") and len(docs)*anchors["batch"]==HELD_N
    for key,r in docs.items():
        assert r["snapshot"]==digest(loc/("before"+key+".pt"))
        for m,x in r["continuations"].items():
            assert signature(x)==output["continued"][key][m] and len(x["steps"])==10
            t["proofs"].append(dict(**tag,view=m,offset=key,input=r["snapshot"],
                  final=x["final"],reply=x["replies"],probe=x["interruptions"],
                  path=signature(x["steps"])))
    if not (loc/"restart.json").exists():
        return
    d=fetch(loc/"restart.json")
    assert d==dict(earlier=digest(loc/"result.json"),proof=signature(output["continued"]),
                    histories=HELD_N,models=len(VIEWS),updates=10)
    t["restarts"].append(dict(**tag,**d))
    for view in VIEWS:
        t["decisions"].append(dict(**tag,**ruling(scores,view)))


def emit():
    t=defaultdict(list)
    _,panels,seal=create(ROOT)
    assert signature(seal)==SEAL
    codec=alphabet(ROOT)
    for i in (1,2,3):
        for arm in MODELS:
            p=folder(ROOT,arm,i)
            if not (p/"settings.json").exists():
                continue
            ref=directory(ROOT,arm,i)
            tag=dict(arm=arm,seed=i)
            cfg=settings(arm,i,fetch(ref/"settings.json"),fetch(ref/"local"/"result.json"))
            assert fetch(p/"settings.json")==cfg
            assert cfg["order"]==proof(order(i))
            t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
            jobs=review(t,p,tag,cfg,seal)
            if jobs and (p/"check"/"settings.json").exists():
                source=ref/"check"/"answers.private"
                assert fetch(source.parent/"result.json")["outputs"]==digest(source)
                anchors=schedule(cfg,jobs,digest(source))
                evaluate(t,p/"check",tag,anchors,panels,codec,json.loads(source.read_bytes()))
    print("STEWARD",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        chunk=dict(training=3100,replies=2200).get(k)
        if chunk:
            for j in range(0,len(rows),chunk):
                report.output("steward_"+k+"_%02d.csv"%(j//chunk+1),rows[j:j+chunk])
        else:
            report.output("steward_"+k+".csv",rows)


if __name__=="__main__":
    emit()

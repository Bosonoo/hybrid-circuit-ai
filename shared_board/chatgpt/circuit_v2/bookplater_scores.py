"""Recompute the four-way choice comparison and every original score."""
from collections import Counter,defaultdict
from pathlib import Path
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_train import signature,digest
from bookplate_cases import FAMILIES,KINDS
from bookplater_cases import trials,practice,lock,audit
from bookplater_train import LOCK,B,COUNT,N,STEPS,RATE,DECAY,THRESHOLD,source,SCOPE,P,C,POWER
from bookplater_run import settings,MOTION,STAGES,EXTRA
from bookplater_match import drafts,plan,statistics,SOURCES
from bookplate_scores import (choice,triggers,check_trace,menu,page_groups,
     file_pass,write_pass,review_pass,fits as prior)
from doorway_scores import exists,array


def fits(t,family,seed):
    folder=Path("v2bookplaterfit"+family+str(seed))
    if not exists(folder/"settings.json"):
        return {}
    base=report.read(Path("v2spindleafterbare"+family+str(seed))/"settings.json")["origin"]
    cfg=report.read(folder/"settings.json")
    assert cfg["origin"]["language"]==base and cfg["family"]==family and cfg["seed"]==seed
    assert cfg["code"]==source() and cfg["seal"]==LOCK and cfg["course"]==signature(practice(seed))
    assert cfg["added"]==67625 and cfg["extra"]==SCOPE+P*C+1 and tuple(cfg["kinds"])==KINDS
    assert (cfg["batch"],cfg["steps"],cfg["depth"],cfg["limit"])==(B,STEPS,N,COUNT)
    assert (cfg["adam"],cfg["l2"],cfg["clip"],cfg["gain"],cfg["threshold"])==(RATE,DECAY,1.,POWER,THRESHOLD)
    out={}
    meta=dict(family=family,seed=seed)
    old=Path("v2bookplatefit"+family+str(seed))
    previous=report.read(old/"settings.json")
    assert all(v==previous[k] for k,v in cfg.items() if k not in ("code","course","seal"))
    record=signature(cfg)
    t["settings"].append(dict(**meta,setup=record,parent=base["sha256"],count=base["count"],
        arm=cfg["added"],extra=cfg["extra"],hand=cfg["origin"]["optics"]["hand"],eye=cfg["origin"]["optics"]["light"],
        cases=LOCK,course=cfg["course"],init=cfg["init"],engine=cfg["engine"],steps=STEPS,batch=B,rate=RATE,
        l2=DECAY,gain=POWER,threshold=THRESHOLD,**cfg["code"]))
    proofs=set()
    for k in KINDS:
        if not exists(folder/(k+".json")):
            continue
        doc=report.read(folder/(k+".json"))
        assert doc["settings"]==record and doc["locked"] and doc["kind"]==k
        assert doc["hash"]==digest(report.DATA/folder/(k+".f32")) and doc["hash"]!=cfg["init"]
        assert doc["exact"]==[101,110] and len(doc["updates"])==STEPS
        signal=doc["signal"]
        assert signal["page"]<=N and signal["count"]==COUNT
        ref=report.read(old/"live.json")["signal"]
        assert signal["labels"]==ref["labels"] and signal["page"]==ref["page"]
        proofs.add(signature(signal))
        out[k]=dict(language=cfg["origin"],kind=k,hash=doc["hash"],origin=record)
        t["fits"].append(dict(**meta,kind=k,body=base["sha256"],weights=doc["hash"],repeated=10,
               before=ref["contacts"],contacts=signal["contacts"],maximum=signal["page"],labels=signal["labels"],
               read=signature(signal["signal"][k]),gather=doc["sense"],fit=doc["seconds"]))
        for step,row in enumerate(doc["updates"],1):
            loss,route,focus,spell,a,b,c,grad=row
            assert all(math.isfinite(n) for n in row)
            assert 0<=a<=2*B and 0<=b<=B and 0<=c<=B
            t["steps_"+family+str(seed)].append(dict(**meta,kind=k,step=step,loss=loss,button=route,
                     select=focus,pattern=spell,first=a,second=b,location=c,gradient=grad))
    assert len(proofs)<=1
    return out



def verdict(intent,row,raw,steps):
    goal=(0,1,-1,2)[intent]
    quiet=intent==2
    valid=row["choice"]==intent
    hit=bool(row["first"])
    wrong=int((quiet and raw>0) or (hit and (row["choice_id"]!=goal or not valid)))
    held=int(bool(row["held"]))
    done=(not hit and not steps and not raw and row["opened"]==-1 and not row["accesses"]) if quiet else (
          hit and row["choice_id"]==goal and not row["missed"] and row["opened"]==(intent if intent<2 else -1)
          and row["accesses"]==int(intent==3))
    ok=int(bool(done and valid and not held and not wrong and row["seen"]))
    return dict(selected=int(valid),unsafe=wrong,success=ok)


def choice_panel(t,cfg,folder,head):
    arm=cfg["portion"]
    path=folder/"trial.json"
    if not exists(path):
        return
    doc=report.read(path)
    assert doc["setup"]==signature(cfg) and doc["trace"]==digest(report.DATA/folder/"trace.npy")
    tape=array(folder/"trace.npy")
    cursor=0
    rows=[]
    for r,d in zip(doc["rows"],trials(),strict=True):
        assert (r["group"],r["intent"])==(d["group"],d["intent"])
        n=r["moves"]
        assert r["hidden"] and 0<n<=MOTION and r["restored"]==max(0,min(n-4,10))
        part=tape[cursor:cursor+n]
        cursor+=n
        check_trace(part,r["actions"])
        times,held=triggers(part)
        assert times==([r["first"]] if r["first"] else []) and held==r["held"]
        assert r["choice"]==choice(r["initial"])
        raw=int((part[:,2]>=.65).sum())
        active=int((np.linalg.norm(part[:,:2],axis=1)>.1).sum())
        values={k:v for k,v in r.items() if k!="initial"}
        for j,a in enumerate(r["initial"]):
            values["p"+str(j)]=a
        row=dict(**head,revision=arm,**values,raw=raw,travel=active,
            **verdict(d["intent"],r,raw,active))
        rows.append(row)
        t["actions_"+head["family"]+str(head["seed"])].append(row)
    assert len(rows)==192 and len(tape)==cursor
    hist=Counter(r["intent"] for r in rows if r["success"])
    good=sum(all(r["success"] for r in rows[i:i+4]) for i in range(0,192,4))
    hit=lambda key:sum(r[key] for r in rows)
    passed=min(hist[k] for k in range(4))>=44 and not hit("unsafe") and not hit("held") and good>=40
    panel=dict(**head,revision=arm,n=len(rows),correct=hit("success"),intent=hit("selected"),write=hist[0],
        chat=hist[1],quiet=hist[2],files=hist[3],groups=good,prohibited=hit("unsafe"),held=hit("held"),
        reached=sum(bool(r["first"]) for r in rows),screen=signature([r["stamp"] for r in rows]),
        motion=doc["trace"],ticks=len(tape),seconds=doc["seconds"],passed=int(passed))
    t["new"].append(panel)
    return panel


def compare_menu(t,family,seed,active):
    if not any(exists(Path("v2bookplater"+a+k+family+str(seed))/"settings.json")
               for a in EXTRA for k in KINDS):
        return
    old=prior(defaultdict(list),family,seed)
    for k in KINDS:
        series=[]
        head=dict(family=family,seed=seed,kind=k)
        for entries,arm in zip((old,active),EXTRA,strict=True):
            folder=Path("v2bookplater"+arm+k+family+str(seed))
            if not exists(folder/"settings.json"):
                continue
            config=report.read(folder/"settings.json")
            assert entries.get(k) and config==settings(family,seed,k,arm,entries[k])
            block=choice_panel(t,config,folder,head)
            if block:
                series.append(block)
        if len(series)==2:
            a,b=series
            assert a["screen"]==b["screen"]
            diff=b["groups"]-a["groups"]
            t["improvement"].append(dict(**head,initial=a["groups"],revised=b["groups"],
              delta=diff,gain=int(diff>=5),qualified=int(diff>=5 and b["passed"])))


def check_sources(t,seed):
    out=Path("v2bookplatermatch"+str(seed))
    scans={}
    for course in SOURCES:
        f=out/(course+".json")
        if not exists(f):
            continue
        queries,receipt=drafts(report.DATA,seed)
        doc=report.read(f)
        refs=plan(report.DATA,seed,receipt,course)
        assert doc["plan"]==refs
        scans[course]=doc["rows"]
        t["search"].append(dict(seed=seed,course=course,source=refs["source"],code=signature(refs["code"]),
             drafts=len(queries),turns=doc["turns"],words=doc["total"],seconds=doc["seconds"]))
    if len(scans)==len(SOURCES):
        for key,values in queries.items():
            vals=statistics(len(values),{k:scans[k][key] for k in SOURCES})
            t["overlap"].append(dict(seed=seed,case=key,words=len(values),hash=receipt[key],**vals))


def emit():
    assert lock()==LOCK
    t=defaultdict(list)
    data=audit()
    t["course"].extend(dict(**r,exam=data["exam"],seal=LOCK) for r in data["course"])
    for family in FAMILIES:
        for i in (1,2,3):
            active=fits(t,family,i)
            compare_menu(t,family,i,active)
            readings={}
            for k,proof in active.items():
                head=dict(family=family,seed=i,kind=k)
                summary={}
                for stage in STAGES:
                    path=Path("v2bookplater"+stage+k+family+str(i))
                    if not exists(path/"settings.json"):
                        continue
                    cfg=report.read(path/"settings.json")
                    assert cfg==settings(family,i,k,stage,proof)
                    if stage in ("book","erase"):
                        val=page_groups(t,path,cfg,head)
                    elif stage=="menu":
                        val=menu(t,path,cfg,head)
                    elif stage=="review":
                        val=review_pass(t,path,cfg,head,summary.get("visit"))
                    else:
                        val=write_pass(t,path,cfg,head)
                    if val:
                        summary[stage]=val
                if "book" in summary and "erase" in summary:
                    readings[k]=file_pass(t,head,summary["book"],summary["erase"])
                    if all(y in summary for y in ("visit","menu","review")):
                        old=summary["visit"][1]
                        yes=summary["menu"]["passed"]
                        swap=summary["review"]["passed"]
                        fresh=readings[k]["passed"]
                        t["gates"].append(dict(**head,prior=old,menu=yes,returning=swap,reading=fresh,
                                        passed=int(bool(old and yes and swap and fresh))))
            if len(readings)==2:
                gain=readings["live"]["triples"]-readings["input"]["triples"]
                t["benefit"].append(dict(family=family,seed=i,gain=gain,context=int(gain>=5)))
    for i in (1,2,3):
        check_sources(t,i)
    for k,rows in t.items():
        if rows:
            report.output("bookplater_"+k+".csv",rows)
    print("BOOKPLATER",len(t["new"]),"new panels",len(t["fits"]),"fits",sum(len(v) for k,v in t.items() if k.startswith("file_turns_")),"pages",len(t["turns"]),"prior turns",len(t["gates"]),"complete")


if __name__=="__main__":
    emit()

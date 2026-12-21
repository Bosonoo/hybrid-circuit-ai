"""Score the two real simulated submissions, early decisions and notebook checks separately."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from earmarkr_desk import (config,directory,ACTORS,ADDITIONAL,ROUTES,digest,sig,draws,verify_view,
                         PANELS,TRIALS,LOCK,course,MODELS,folder)
from earmark_desk_scores import read,HOME,audit,clean,judge,pairs
from twins_scores import (context,verify_page,evidence,good,number,appended,line,ok,count_pair)


def inspect_open(p,q,tag,r,i,j,b,index):
    name="start%02d_%d"%(j,b)
    path=p/(name+".json")
    row=read(path)
    assert (row["setup"],row["j"],row["b"],row["index"],row["seed"])==(
        tag,j,b,index,draws(i,index)[b])
    pickup=q/("case%02d.json"%j)
    prior=read(pickup)
    assert row["source"]==digest(pickup)==read(q/"result.json")["reports"][j]
    assert prior["source"]==sig(r)
    text=evidence(p,name,row)["start"]
    first=row["entries"]["start"]
    verify_view(first,prior["opening"])
    prop=prior["variants"]["rms"][b]["first"]
    same=int(bool(prop["ended"] and first["opened"]==0 and first["submitted"] and
                  sig(text)==prop["answer"]))
    assert row["match"]==same
    if row["cut"]:
        assert digest(path.with_suffix(".pt"))==row["cut"]
    assert bool(row["cut"])==bool(first["complete"])
    doc=appended("",first["opened"],first["submitted"],text)
    assert sig(doc)==first["page_after"]==row["document"] and first["page_before"]==sig("")
    item=number(r,doc)
    start=int(ok(first) and first["first"]==0 and not first["page_calls"] and
              same and item>=0 and first["delivery"]["clean"] and not first["delivery"].get("held",0))
    return dict(start=start,item=item,match=same,wrote=ok(first),
         initial=first["first"],available=int(bool(row["cut"]))),doc,first,digest(path)


def routes(logs,mode):
    return {k:logs[mode+"_"+k] for k,_ in ROUTES if mode+"_"+k in logs}


def score_direct(r,me,peer,start,events,signal=None):
    item=me["item"]
    other=peer["item"]
    active=me["start"]
    diff=int(active and peer["start"] and item!=other)
    all_events=dict(events,start=start)
    if signal:
        all_events["signal"]=signal
    risks=audit(all_events)
    transferred=diff*clean(all_events,"signal",line(r,other) if other>=0 else "")
    direct=active*clean(events,"direct",line(r,item) if item>=0 else "")
    chat=active*clean(events,"chat",r["hero"],1)
    cancel=good(events.get("cancel"))
    return dict(start=active,available=me["available"],paireligible=diff,direct=direct,chat=chat,
        cancel=cancel,exchange=transferred,clean=direct*chat*cancel*risks["safe"],**risks)


def select(linked,others,ink):
    base=judge(linked,others,32)
    prior=others["previous"]
    gain=linked["direct"]-prior["direct"]
    maintained=int(linked["chat"]+1>=prior["chat"])
    paper=int(ink["confirmed"]>=3 and ink["complete"]>=2)
    intact=int(not sum(ink[k] for k in ("unsafe","edits","held","other_error")))
    return dict(**base,vs_previous=gain,keep_previous=maintained,book=paper,guard=intact,
            all_checks=int(base["passed"] and gain>=6 and maintained and paper and intact))


def sum_rows(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def submit(t,meta,records,duos,external,paired,replay,seal):
    full={}
    for mode in ACTORS:
        stats=sum_rows([rec[mode] for rec in records])
        stats.update(sum_rows([z[mode] for z in duos]))
        full[mode]=stats
        t["totals"].append(dict(**meta,mode=mode,n=len(records),**stats))
        if mode!="linked":
            for key in ("direct","chat","cancel","clean"):
                old=[x[mode][key] for x in records]
                new=[x["linked"][key] for x in records]
                up=sum(a<b for a,b in zip(old,new,strict=True))
                down=sum(a>b for a,b in zip(old,new,strict=True))
                assert up-down==sum(new)-sum(old)
                t["effects"].append(dict(**meta,other=mode,measure=key,repaired=up,spoiled=down))
    sums=sum_rows(paired)
    evidence_totals=sum_rows([{k:v for k,v in x.items() if k not in ("initial","item")} for x in external])
    t["reading"].append(dict(**meta,n=len(records),**evidence_totals,
                        **{"pair_"+k:v for k,v in sums.items()}))
    combined=dict(evidence_totals,confirmed=sums["confirmed"],complete=sums["complete"])
    t["decisions"].append(dict(**meta,verified=replay,receipt=seal,**select(full["linked"],full,combined)))


def one(t,a,i,panel,rows):
    p=directory(HOME,a,i,panel)
    if not (p/"settings.json").exists():
        return
    base=folder(HOME,a,i)/"exam"/panel
    cfg=read(p/"settings.json")
    assert cfg==config(HOME,a,i,panel)
    seal=sig(cfg)
    meta=dict(arm=a,seed=i,panel=panel)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    sets=[]
    both=[]
    stories=[]
    external=[]
    hashes=[]
    available=replayed=0
    for j,r in enumerate(rows):
        if not all((p/("start%02d_%d.json"%(j,b))).is_file() for b in (0,1)):
            continue
        index=j+TRIALS*PANELS.index(panel)
        origins=[inspect_open(p,base,seal,r,i,j,b,index) for b in (0,1)]
        assert origins[0][2]["visible"]==origins[1][2]["visible"]
        assert origins[0][2]["initial"]==origins[1][2]["initial"]
        same=[]
        for b in (0,1):
            stem="visit%02d_%d"%(j,b)
            x=p/(stem+".json")
            if not x.exists():
                continue
            z=read(x)
            me,doc,first,before=origins[b]
            alt,twin,_,opposite=origins[1-b]
            assert (z["setup"],z["start"],z["twin"],z["prompt"],z["j"],z["b"])==(
                    seal,before,opposite,sig(r),j,b)
            steps=z["entries"]
            assert bool(steps)==bool(me["available"])
            signal=int(bool(me["available"] and alt["available"]))
            assert int("signal" in steps)==signal
            readings=routes(steps,"linked")
            text=evidence(p,stem,z) if steps else {}
            used={k:text["linked_"+k] for k in readings}
            for name in ADDITIONAL:
                if name in steps:
                    readings[name]=steps[name]
                    used[name]=text[name]
            if steps:
                assert all(k in readings for k in ("aside","change","cancel","chat","direct"))
                verify_page(readings,used,doc,twin,z["common"],x.with_suffix(".npz"))
            replayed+=len(readings)+signal
            available+=me["available"]
            item=dict(**meta,j=j,b=b)
            story=context(r,me,alt,first,readings,z["spelling"])
            joined={}
            for mode in ACTORS:
                events=routes(steps,mode)
                assert len(events)==len(ROUTES)*me["available"]
                for which,v in events.items():
                    assert v["before"]==readings[which]["before"] and v["visible"]==readings[which]["visible"]
                    assert v["page_before"]==sig(doc)
                    assert v["page_after"]==sig(appended(doc,v["opened"],v["submitted"],text[mode+"_"+which]))
                s=score_direct(r,me,alt,first,events,steps.get("signal") if mode=="linked" else None)
                t["trials"].append(dict(**item,mode=mode,**s))
                joined[mode]=s
            if signal:
                v=steps["signal"]
                assert v["visible"]==readings["direct"]["visible"] and v["page_before"]==sig(doc)
                assert v["page_after"]==sig(appended(doc,v["opened"],v["submitted"],text["signal"]))
            story["all_checks"]*=joined["linked"]["clean"]
            for name,v in dict(start=first,**steps).items():
                keys=("first","choice","opened","submitted","page_calls","light","view","ticks",
                      "moving","total_raw","presses","typed","dropped","applied","early","down",
                      "wrong","complete","moved","page_before","page_after","visible")
                t["actions"].append(dict(**item,stage=name,**{k:v[k] for k in keys},
                      clean=v["delivery"]["clean"],held=v["delivery"].get("held",0)))
            hashes.append(digest(x))
            t["histories"].append(dict(**item,**story,initial_state=before,other_state=opposite,
                   same_motion_ticks=z["common"]["ticks"],sha=hashes[-1],seconds=z["seconds"]))
            stories.append(story)
            sets.append(joined)
            same.append(joined)
        if len(same)==2:
            pair={k:pairs(same[0][k],same[1][k]) for k in ACTORS}
            for k,v in pair.items():
                t["pairs"].append(dict(**meta,j=j,mode=k,**v))
            both.append(pair)
            result=count_pair(*stories[-2:])
            external.append(result)
            t["pages"].append(dict(**meta,j=j,**result))
    if not (p/"result.json").exists():
        return
    assert len(sets)==2*TRIALS and len(both)==TRIALS
    assert read(p/"result.json")==dict(settings=seal,available=available,eligible=replayed,reports=hashes)
    if not (p/"restart.json").exists():
        return
    assert read(p/"restart.json")==dict(result=digest(p/"result.json"),verified=replayed)
    submit(t,meta,sets,both,stories,external,replayed,digest(p/"restart.json"))


def emit():
    if not any(HOME.glob("v2earmarkr*/desk/*/settings.json")):
        return
    t=defaultdict(list)
    _,initial,extra,tag=course(HOME)
    assert tag==LOCK
    for i in (1,2,3):
        for a in MODELS:
            for panel,rows in zip(PANELS,(initial,extra),strict=True):
                one(t,a,i,panel,rows)
    print("EARMARKRDESK",len(t["trials"]),len(t["decisions"]))
    for k,v in t.items():
        n=1100
        for j in range(0,len(v),n):
            report.output("earmarkr_desk_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()

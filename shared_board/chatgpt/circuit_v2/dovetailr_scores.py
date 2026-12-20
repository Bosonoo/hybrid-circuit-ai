"""Same delayed messages before or after a transfer, crossed with broader questions."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from dovetail_scores import training,panel_scores
from dovetailr_fit import (COURSES,PANELS,MODE,BODIES,LATCH,examples,geometry,location,
    audit,setting,check_optical,evaluate_from,targets,signature,digest,directory)

DATA=report.DATA
LEFT=("plain","style","passive","ask","both","delay","length","lower","earlier","twice")


def decision(lookup,k):
    def at(name,v="actual"):
        return lookup[k,name,v]
    task={name:at(name)["six"] for name in LEFT}
    ok=bool(task["plain"]>=40 and task["style"]>=36 and task["ask"]>=36
             and task["both"]>=30 and task["delay"]>=30 and task["earlier"]>=48)
    transferred=at("plain","exchange")["donor_six"]
    cleared=at("plain","clear")["six"]
    noaction=sum(at(name)["unwanted"] for name in PANELS)
    before=sum(at(name)["any_before"] for name in PANELS)
    menu=all(10*at("menu")[kind+"_ok"]>=9*at("menu")[kind] for kind in ("write","chat"))
    skill=at("writer")["qualified"]
    copied=at("copy")["qualified"]
    equip=not noaction and menu and skill==16 and copied>=90 and min(task[x] for x in
                                                            ("passive","length","lower"))>=24
    strict=bool(task["twice"]>=24 and not at("twice")["any_before"])
    recall=bool(transferred>=36 and cleared<=2)
    return dict(**task,exchange=transferred,blank=cleared,unwanted=noaction,any_before=before,
        delayed_early=at("delay")["any_before"],two_early=at("twice")["any_before"],
        names=at("delay")["exact"],routes=at("delay")["task"],applications=skill,
        copied=copied,ordinary=int(menu),sufficient=int(ok),holding=int(recall),delivery=int(equip),
        repeated=int(strict),ready=int(bool(ok and recall and equip and strict)))


def contrast(data):
    d=data["joint"]
    hold=data["broad"]
    same=data["between"]
    direct=d["delay"]-hold["delay"]
    ask=d["ask"]-same["ask"]
    both=d["both"]-same["both"]
    clean=not(d["plain"]+2<hold["plain"] or d["unwanted"]>hold["unwanted"])
    prior=not(d["plain"]+2<same["plain"] or d["unwanted"]>same["unwanted"])
    order=int(direct>=8 and d["delay"]>=30 and clean)
    words=int(min(ask,both)>=4 and d["both"]>=30 and prior)
    return dict(delay_gain=direct,plain_change=d["plain"]-hold["plain"],
         delay_actions=d["unwanted"]-hold["unwanted"],narrow_delay=same["delay"]-data["before"]["delay"],
         ask_gain=ask,both_gain=both,wide_ordinary=d["plain"]-same["plain"],
         wide_actions=d["unwanted"]-same["unwanted"],early_ask=hold["ask"]-data["before"]["ask"],
         early_both=hold["both"]-data["before"]["both"],order=order,words=words,
         ready=d["ready"],passed=int(bool(d["ready"] and order and words)))


def records(t,m,base,deck):
    f,i=m["family"],m["seed"]
    loc=location(Path(),f,i)
    fits={}
    ex={}
    original=directory(Path(),f,i)
    old=report.read(original/MODE/"result.json")
    for k in COURSES:
        p=loc/k
        meta,proof=training(t,DATA,p,dict(**m,course_arm=k))
        if meta is None:
            continue
        assert meta==setting(base,k,deck)
        t["revision"].append(dict(**m,course=k,settings=signature(meta),**meta["revisions"]))
        if proof:
            assert set(proof)=={MODE}
            r=proof[MODE]
            assert r["start"]==old["start"] and r["schedule"]==old["schedule"]
            ex[k]=report.read(p/"practice.json")["light"]
            fits[k]=r
    if len(fits)==len(COURSES):
        check_optical(ex)
        return evaluate_from(base,fits)


def emit():
    t=defaultdict(list)
    deck=audit()
    assert signature(deck)==LATCH
    for k,v in deck.items():
        t["cases"].append(dict(group=k,lock=LATCH,**v))
    groups={k:examples(k) for k in PANELS}
    ref={k:tuple(v.numpy() for v in targets(r)) for k,r in groups.items()}
    for i in (1,2,3):
        for f in BODIES:
            if not (location(DATA,f,i)/COURSES[0]/"settings.json").is_file():
                continue
            m=dict(seed=i,family=f)
            original=directory(Path(),f,i)
            meta=report.read(original/"settings.json")
            cfg=records(t,m,meta,deck)
            sub=location(Path(),f,i)/"check"
            if cfg is None or not (DATA/sub/"settings.json").is_file():
                continue
            assert cfg==report.read(sub/"settings.json")
            done=(DATA/sub/"result.json").is_file()
            if done:
                receipt=report.read(sub/"result.json")
                assert receipt["settings"]==signature(cfg) and set(receipt["panels"])==set(PANELS)
            lookup={}
            for name in PANELS:
                path=sub/(name+".json")
                if not (DATA/path).exists():
                    assert not done
                    continue
                doc=report.read(path)
                assert doc["settings"]==signature(cfg) and set(doc["modes"])==set(COURSES)
                assert doc["geometry"]==geometry(name) and doc["panel"]==name
                if done:
                    assert receipt["panels"][name]==digest(DATA/path)
                same=original/"check"/(name+".json")
                matched=int(name!="twice" and (DATA/same).is_file())
                if matched:
                    prior=report.read(same)
                    assert prior["exposure"]==doc["exposure"] and prior["shared"]==doc["shared"]
                t["checks"].append(dict(**m,**{**doc["exposure"],"panel":name},earlier=matched,
                       geometry=geometry(name),shared=doc["shared"],receipt=digest(DATA/path),
                       time=doc["seconds"],prefix=doc["max_shared"]))
                for k,a in doc["modes"].items():
                    file=DATA/sub/(name+"_"+k+".npz")
                    assert digest(file)==a["trace"]
                    with np.load(file,allow_pickle=False) as z:
                        trace={h:z[h] for h in z.files}
                    rows=defaultdict(list)
                    tmp={}
                    panel_scores(rows,tmp,dict(**m,mode=k),geometry(name),a,trace,groups[name],ref[name])
                    for batch,values in rows.items():
                        for v in values:
                            v["panel"]=name
                            t[batch].append(v)
                    for (mode,_,variant),row in tmp.items():
                        lookup[mode,name,variant]=row
                    t["records"].append(dict(**m,mode=k,panel=name,
                         **{q:v for q,v in a.items() if q!="conditions"}))
            if done:
                results={k:decision(lookup,k) for k in COURSES}
                for k,r in results.items():
                    t["decisions"].append(dict(**m,mode=k,**r))
                t["comparison"].append(dict(**m,**contrast(results)))
    print("DOVETAILR",len(t["fits"]),len(t["records"]),len(t["comparison"]))
    for k,rows in t.items():
        for j in range(0,len(rows),2000):
            suffix=("_%02d"%(1+j//2000)) if k in ("pairs","panels","roles","actions") else ""
            assert suffix or j==0
            report.output("dovetailr_"+k+suffix+".csv",rows[j:j+2000])


if __name__=="__main__":
    emit()

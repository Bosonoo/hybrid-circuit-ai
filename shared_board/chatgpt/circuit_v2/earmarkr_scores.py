"""Compare fitted scales and all matched responses without exposing actual text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from earmarkr_run import (config,course,digest,sig,settings,folder,TRIALS,PANELS,
                          VARIANTS,VERSIONS,LOCK,MODELS,old)
from earmarkr_cases import draws
from earmark_scores import (load,lessons,score_sample,flip,success,aggregate,HOME)


def comparisons(t,tag,history,groups):
    counts={}
    for version in VERSIONS:
        counts[version]={}
        for mode in VARIANTS:
            a=aggregate([row[version][mode] for row in history])
            b=aggregate([row[version][mode] for row in groups])
            counts[version][mode]=dict(**a,**b)
            t["totals"].append(dict(**tag,scale=version,mode=mode,n=len(history),**a,**b))
    controls=[("old","linked"),("rms","prior"),("rms","parent"),("rms","cut")]
    for name,which in controls:
        for key in ("direct","chat","own","corrected","all_checks","cancel"):
            scores=[(v[name][which][key],v["rms"]["linked"][key]) for v in history]
            repaired=sum(y>x for x,y in scores)
            spoiled=sum(y<x for x,y in scores)
            gain=counts["rms"]["linked"][key]-counts[name][which][key]
            assert repaired-spoiled==gain
            t["effects"].append(dict(**tag,scale=name,vs=which,measure=key,
                                      n=len(scores),repaired=repaired,spoiled=spoiled,gain=gain))
    parent=counts["old"]["linked"]
    outcome=counts["rms"]["linked"]
    changed=outcome["direct"]-parent["direct"]
    protection=int(all(outcome[k]+1>=parent[k] for k in ("chat","own","corrected")))
    repaired_pairs=sum(z["rms"]["linked"]["pair"] and not z["old"]["linked"]["pair"] for z in groups)
    spoiled_pairs=sum(z["old"]["linked"]["pair"] and not z["rms"]["linked"]["pair"] for z in groups)
    original=success(outcome,counts["rms"])
    return dict(**original,vs_initial=changed,stable=protection,
       fixed=repaired_pairs,lost=spoiled_pairs,motor=int(changed>=6 and repaired_pairs>=2),
       passed=int(original["pass_full"] and protection and changed>=6))


def aggregate_panel(t,a,i,panel,cfg,test):
    p=folder(HOME,a,i)/"exam"/panel
    parts=[]
    groups=[]
    known=[]
    tag=dict(arm=a,seed=i,panel=panel)
    for j,r in enumerate(test):
        path=p/("case%02d.json"%j)
        if not path.exists():
            continue
        z=load(path)
        ix=j+PANELS.index(panel)*TRIALS
        assert z["stamp"]==sig(cfg) and z["source"]==sig(r)
        assert (j,panel,ix)==(z["j"],z["panel"],z["index"])
        assert z["seconds"]>0 and z["opening"]["identical"]==1
        assert set(z["variants"])==set(VERSIONS)
        known.append(digest(path))
        key=dict(**tag,j=j,familiar=int(j%8<4))
        t["sources"].append(dict(**key,receipt=known[-1],opening=z["opening"]["image"],
                                   seconds=z["seconds"],case=z["source"],initial=z["opening"]["initial"]))
        if panel=="original":
            refpath=old.folder(HOME,a,i)/"answers"/path.name
            receipt=load(refpath.parent/"result.json")["reports"][j]
            assert digest(refpath)==receipt
            origin=load(refpath)
            assert origin["samples"]==z["variants"]["old"] and z["opening"]==origin["opening"]
        two=[]
        for b in (0,1):
            q={}
            pair=z["variants"]
            base=pair["old"][b]
            for version in VERSIONS:
                row=pair[version][b]
                assert row["first"]==base["first"]
                assert row["models"]["parent"]==base["models"]["parent"]
                for k in ("view","interrupted","corrected"):
                    assert row[k]==base[k]
                q[version]=score_sample(t,dict(**key,scale=version,b=b,draw=draws(i,ix)[b]),
                            r,row,pair[version][1-b],z["opening"])
            two.append(q)
        parts.extend(two)
        joined={}
        for version in VERSIONS:
            both={}
            for mode in VARIANTS:
                u=flip(two[0][version][mode],two[1][version][mode])
                both[mode]=u
                t["pairs"].append(dict(**key,scale=version,mode=mode,**u))
            joined[version]=both
        groups.append(joined)
    if not (p/"result.json").exists():
        return
    assert len(known)==TRIALS and load(p/"result.json")==dict(stamp=sig(cfg),reports=known)
    result=comparisons(t,tag,parts,groups)
    t["decisions"].append(dict(**tag,**result,receipt=digest(p/"result.json")))


def one(t,a,i,data):
    p=folder(HOME,a,i)
    if not (p/"settings.json").exists():
        return
    tag=dict(arm=a,seed=i)
    cfg=load(p/"settings.json")
    assert cfg==settings(HOME,a,i)
    path=old.folder(HOME,a,i)
    initial=load(path/"settings.json")
    for k in ("initial","plan","new","parent","updates","rate","cap","width","paths"):
        assert cfg[k]==initial[k]
    seal=load(path/"practice.json")["lock"]
    if not lessons(t,tag,p,cfg,seal):
        return
    assert digest(p/"practice.json")==digest(path/"practice.json")==cfg["tape"]
    dest=p/"exam"
    if not (dest/"settings.json").exists():
        return
    info=load(dest/"settings.json")
    assert info==config(HOME,a,i)
    t["setup"].append(dict(**{k:v for k,v in info.items() if k!="sources"},**info["sources"]))
    for panel,questions in zip(PANELS,data,strict=True):
        aggregate_panel(t,a,i,panel,info,questions)
    if (dest/"result.json").is_file():
        expected=[digest(dest/m/"result.json") for m in PANELS]
        assert load(dest/"result.json")==dict(sets=expected,stamp=sig(info))


def emit():
    if not any(HOME.glob("v2earmarkr*/settings.json")):
        return
    t=defaultdict(list)
    _,prior,additional,tag=course(HOME)
    assert tag==LOCK
    for i in (1,2,3):
        for a in MODELS:
            one(t,a,i,(prior,additional))
    print("EARMARKR",len(t["fits"]),len(t["trials"]),len(t["decisions"]))
    for k,rows in t.items():
        n=3072 if k=="training" else 800
        for j in range(0,len(rows),n):
            report.output("earmarkr_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()

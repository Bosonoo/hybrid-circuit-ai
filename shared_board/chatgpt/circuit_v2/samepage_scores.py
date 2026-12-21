"""SAMEPAGE. Denominators include invalid openings. Conditionals name their opportunities."""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from samepage_run import (config,digest,sig,MODELS,TRIALS,MESSAGES,folder,fitted,
                           course,LOCK,CONTINUE,NEXT,slim)
from earmark_run import policy
from torch import tensor

HOME=report.DATA


def load(p):
    return report.read(p.relative_to(HOME))


def check(row,target):
    for v in (row["direct"],*row["views"]):
        assert policy(tensor(v["menu"]))==v["route"]
        assert not v["exact"] or v["ended"]
    assert len(row["views"])==2*target["eligible"]
    assert target["eligible"] in (0,1)
    # A file substitution may have no effect. Score that as an outcome.


def marks(x,started,wait):
    m=x["direct"]
    a=m["route"]
    valid=int(started and wait)
    speak=m["exact"]*valid
    def complete(z):
        return int(z["route"]==0 and z["exact"])
    page=valid*complete(x["views"][0]) if valid else 0
    other=valid*complete(x["views"][1]) if valid else 0
    return dict(route=a,eligible=valid,write=int(a==0),wait=int(a==2),chat=int(a==1),
          files=int(a==3),raw=speak,direct=int(a==0)*speak,offered=page,
          changed=other,sought=int(a==3)*page,responded=int(a==0)*speak+int(a==3)*page,
          sensitive=int(a==3)*page*other,possible=int(bool(speak or page)),
          repair=page*(1-speak),spoil=speak*(1-page),
          useful=int(a==3)*page*(1-speak),costly=int(a==3)*speak*(1-page),
          noise=int(a==3 and not valid),side_unsafe=int(not wait))


def summary(rows):
    return {k:sum(x[k] for x in rows) for k in rows[0] if k!="route"}


def paired(a,b):
    return dict(choices=int(a["route"]!=b["route"]),files=int(a["files"]!=b["files"]),
           repaired=int(b["responded"]>a["responded"]),spoiled=int(b["responded"]<a["responded"]),
           helped=int(b["raw"]>a["raw"]),lost=int(b["raw"]<a["raw"]))


def rule(z,n):
    power=int(z["repair"]>=16 and z["spoil"]>=16)
    selective=int(5*z["useful"]>=4*z["repair"] and 5*z["costly"]<=z["spoil"])
    # A useful request must also follow a valid change of evidence.
    works=int(4*z["responded"]>=3*n and 5*z["moved"]>=4*z["useful"])
    return dict(power=power,selective=selective,adequate=works,
                passed=power*selective*works*int(not z["side_unsafe"]))


def summarise(t,tag,cells):
    m=len(MESSAGES)
    assert len(cells)==TRIALS*2*m*2
    for pause in (0,1):
        totals=[]
        def readings(v):
            return [cells[j,b,v,pause] for j in range(TRIALS) for b in (0,1)]
        for v in range(m):
            rows=readings(v)
            z=summary(rows)
            totals.append(z)
            t["phrasing"].append(dict(**tag,pause=pause,v=v,n=len(rows),**z))
        for a in range(m):
            for b in range(a+1,m):
                effects=[paired(x,y) for x,y in zip(readings(a),readings(b),strict=True)]
                t["comparison"].append(dict(**tag,pause=pause,left=a,right=b,n=len(effects),
                                      **summary(effects)))
        changed=[]
        for j in range(TRIALS):
            for b in (0,1):
                row=[cells[j,b,v,pause] for v in range(m)]
                def flexible(k):
                    return int(len({x[k] for x in row})>1)
                u=dict(route_change=flexible("route"),file_change=flexible("files"),
                       outcome_change=flexible("responded"),raw_change=flexible("raw"),
                       offered_change=flexible("offered"))
                changed.append(u)
                t["states"].append(dict(**tag,pause=pause,j=j,b=b,**u))
        def delta(rows):
            counts=[r["responded"] for r in rows]
            return max(counts)-min(counts)
        shifts=summary(changed)
        span=delta(totals)
        result=summary(totals)
        size=TRIALS*2*m
        t["totals"].append(dict(**tag,pause=pause,n=size,**result,**shifts,
              spread=span,new_spread=delta(totals[4:]),old_spread=delta(totals[:4]),
              wording=int(shifts["outcome_change"]>=12 and span>=10),**rule(result,size)))
    pairs=[(cells[j,b,v,0],cells[j,b,v,1]) for j in range(TRIALS) for b in (0,1) for v in range(m)]
    z=summary([paired(a,b) for a,b in pairs])
    t["interruption"].append(dict(**tag,n=len(pairs),**z,
        initiated=sum(y["files"]>x["files"] for x,y in pairs),
        withdrew=sum(y["files"]<x["files"] for x,y in pairs)))


def one(t,a,i,deck):
    tag=dict(arm=a,seed=i)
    p=folder(HOME,a,i)
    if not (p/"settings.json").is_file():
        return
    info=load(p/"settings.json")
    assert info==config(HOME,a,i)
    t["settings"].append(dict(**{k:v for k,v in info.items() if k!="code"},**info["code"]))
    base=fitted(HOME,a,i)/"exam"/"additional"
    cells={}
    proofs=[]
    events={}
    for j,r in enumerate(deck):
        path=p/("case%02d.json"%j)
        if not path.is_file():
            continue
        origin=base/path.name
        example=load(origin)
        x=load(path)
        assert (x["stamp"],x["prior"],x["index"])==(sig(info),digest(origin),j)
        assert x["prior"]==load(base/"result.json")["reports"][j]
        assert len(x["readings"])==2 and x["seconds"]>0
        proofs.append(digest(path))
        t["sources"].append(dict(**tag,j=j,prior=x["prior"],seconds=x["seconds"],proof=proofs[-1]))
        for b,trial in enumerate(x["readings"]):
            prior=example["variants"]["rms"][b]
            actual=prior["models"]["linked"]
            assert trial["opening"]==sig(prior["first"])
            assert trial["aside"]==actual["aside"] and trial["eligible"]==prior["first"]["accepted"]
            assert len(trial["rows"])==len(MESSAGES)*2
            for row in trial["rows"]:
                lid,pause=row["label"],row["pause"]
                assert 0<=lid<len(MESSAGES) and pause in (0,1)
                key=(j,b,lid,pause)
                assert key not in cells and row["repeat"]==int(MESSAGES[lid]==r["check"])
                check(row,trial)
                if row["repeat"]:
                    if not pause:
                        assert row["direct"]==slim(actual["direct"])
                    else:
                        assert row["direct"]["route"]==prior["interrupted"]
                        if trial["eligible"]:
                            assert row["views"][0]==slim(prior["view"])
                result=marks(row,trial["eligible"],not pause or trial["aside"]==2)
                result["moved"]=result["useful"]*result["changed"]
                result["same_state"]=int(bool(row["views"]) and row["views"][0]["state"]==row["views"][1]["state"])
                cells[key]=result
                events[key]=dict(repeated=row["repeat"],choice=row["direct"]["menu"][row["direct"]["route"]],
                       submit=row["direct"]["menu"][0],look=row["direct"]["menu"][3],
                       displayed=row["direct"]["text"],readout=row["direct"]["state"])
    if not (p/"result.json").is_file():
        return
    assert load(p/"result.json")==dict(receipts=proofs,stamp=sig(info))
    for key,row in cells.items():
        j,b,v,pause=key
        sham=cells[(j+1)%TRIALS,b,v,pause]
        row["sham"]=sham["files"]*row["offered"]+sham["write"]*row["raw"]
        row["random_repair"]=sham["files"]*row["repair"]
        row["random_spoil"]=sham["files"]*row["spoil"]
        t["cases"].append(dict(**tag,j=j,b=b,v=v,pause=pause,**row,**events[key]))
    summarise(t,tag,cells)


def emit():
    if not any(HOME.glob("v2earmarkr*/samepage/settings.json")):
        return
    _,_,deck,seal=course(HOME)
    assert seal==LOCK and MESSAGES==NEXT[1]+CONTINUE
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            one(t,a,i,deck)
    print("SAMEPAGE",len(t["cases"]),len(t["totals"]))
    for k,v in t.items():
        n=1500
        for j in range(0,len(v),n):
            report.output("samepage_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()

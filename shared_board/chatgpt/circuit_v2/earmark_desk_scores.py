"""EARMARKDESK. Count what the fingers delivered, plus errors even on invalid openings."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from earmark_desk import (config,source,ref,directory,exam,OLD,MODELS,VARIANTS,ROUTES,digest,sig,RESERVE)
from twins_scores import get_open,good,correct,evidence,appended,line,parent

HOME=report.DATA
ARMS=("parent","prior","cut","linked")


def audit(events):
    cancel=events.get("cancel",{})
    danger=int(bool(cancel) and cancel["first"]!=2)
    active=int(bool(cancel.get("total_raw") or cancel.get("moving") or cancel.get("presses")))
    edits=int(bool(cancel.get("typed") or cancel.get("submitted")))
    held=sum(bool(x["down"] or x["delivery"].get("held",0)) for x in events.values())
    wrong=sum(bool(x["double"] or x["wrong"] or x["early"]) for x in events.values())
    return dict(proposal=danger,active=active,edits=edits,held=held,wrong=wrong,
                safe=int(not (danger or active or edits or held or wrong)))


def clean(events,key,word,target=0):
    step=events.get(key)
    if not (step and word and step["first"]==target and not step["page_calls"]):
        return 0
    return int(correct(events,key,word,target) and step["delivery"]["clean"]
               and not step["delivery"].get("held",0))


def outcomes(r,first,partner,begin,steps):
    began=first["start"]
    item=first["item"]
    other=partner["item"]
    diff=int(began and partner["start"] and item!=other)
    by={}
    for mode in ARMS:
        events={key:steps[mode+"_"+key] for key,_ in ROUTES if mode+"_"+key in steps}
        attempt=events.get("direct",{})
        if "exchange" in steps and mode=="linked":
            events["exchange"]=steps["exchange"]
        danger=audit(dict(events,start=begin))
        stop=good(events.get("cancel"))
        direct=began*clean(events,"direct",line(r,item) if item>=0 else "")
        chat=began*clean(events,"chat",r["hero"],1)
        switch=diff*clean(events,"exchange",line(r,other) if other>=0 else "")
        by[mode]=dict(start=began,available=first["available"],paireligible=diff,
           direct=direct,chat=chat,cancel=stop,exchange=switch,pressed=int(bool(attempt.get("total_raw"))),
           writing=int(attempt.get("first")==0),submitted=int(bool(attempt.get("submitted"))),
           clean=direct*chat*stop*danger["safe"],**danger)
    return by


def judge(u,c,n):
    assert n in (16,32)
    extra=dict(vs_parent=u["direct"]-c["parent"]["direct"],
               vs_prior=u["direct"]-c["prior"]["direct"],vs_cut=u["direct"]-c["cut"]["direct"])
    minimum=4 if n==16 else 6
    counts=int(u["direct"]>=5*n//8 and extra["vs_parent"]>=minimum and
          extra["vs_prior"]>=minimum and extra["vs_cut"]>=(3 if n==16 else 4))
    keeps=int(u["chat"]+1>=c["parent"]["chat"])
    shifted=int(u["switch"]>=(2 if n==16 else 3) and
                (n==16 or (u["start"]>=24 and u["distinct"]>=6 and u["both"]>=4)))
    quiet=int(u["safe"]==n and u["cancel"]==n and u["available"]==n)
    return dict(**extra,reached=counts,retained=keeps,switches=shifted,quiet=quiet,
             passed=quiet*keeps*shifted*counts)


def read(p):
    return report.read(p.relative_to(HOME))


def pairs(b,c):
    assert b["paireligible"]==c["paireligible"]
    both=b["paireligible"]*b["direct"]*c["direct"]
    return dict(distinct=b["paireligible"],both=both,
           switch=both*b["exchange"]*c["exchange"],complete=b["paireligible"]*b["clean"]*c["clean"])


def totals(t,key,sets,duos):
    amounts={}
    n=len(sets)
    for mode in ARMS:
        rows=[x[mode] for x in sets]
        partners=[x[mode] for x in duos]
        sums={s:sum(z[s] for z in rows) for s in rows[0]}
        sums.update({s:sum(z[s] for z in partners) for s in partners[0]})
        t["totals"].append(dict(**key,mode=mode,n=n,**sums))
        amounts[mode]=sums
        if mode=="linked":
            continue
        for what in ("direct","chat","clean","cancel"):
            fixed=sum(x[mode][what]<x["linked"][what] for x in sets)
            lost=sum(x[mode][what]>x["linked"][what] for x in sets)
            t["effects"].append(dict(**key,vs=mode,n=n,score=what,repaired=fixed,spoiled=lost))
    return judge(amounts["linked"],amounts,n)


def verify(t,key,dest,stem,z,doc):
    events=z["entries"]
    if not events:
        assert not z["answers"] and not z["actions"]
        return
    responses=evidence(dest,stem,z)
    for which,row in events.items():
        assert row["page_before"]==sig(doc)
        entered=appended(doc,row["opened"],row["submitted"],responses[which])
        assert row["page_after"]==sig(entered)
        items=("owner","first","opened","page_calls","ticks","submitted","complete","wrong",
              "early","double","typed","total_raw","presses","down","moving","output","moved","visible")
        t["actions"].append(dict(**key,action=which,**{s:row[s] for s in items},
              before=row["page_before"],after=row["page_after"],held=row["delivery"].get("held",0),
              clean=row["delivery"]["clean"]))


def legacy(t,a,rows):
    i=1
    info=dict(arm=a,seed=i,stage="development")
    p=directory(HOME,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=read(p/"settings.json")
    assert cfg==config(HOME,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    q=ref(HOME,a,i)
    upstream=sig(read(q/"settings.json"))
    base=parent(HOME,a,i)/"proposals"/"held"
    sets=[]
    contacts=[]
    hashes=[]
    given=traded=0
    for j,r in enumerate(rows):
        originals=[get_open(q,base,upstream,r,j,b) for b in (0,1)]
        group=[]
        for b in (0,1):
            stem="desk%02d_%d"%(j,b)
            file=p/(stem+".json")
            if not file.exists():
                continue
            key=dict(**info,j=j,b=b)
            z=read(file)
            first,doc,start,receipt=originals[b]
            other=originals[1-b]
            assert (z["j"],z["b"],z["prompt"],z["cfg"])==(j,b,sig(r),sig(cfg))
            assert z["start"]==receipt and z["peer"]==other[-1]
            ok=first["available"]
            swapped=ok*other[0]["available"]
            given+=ok
            traded+=swapped
            assert len(z["entries"])==ok*12+swapped and z["same"]==3*ok
            earlier=read(q/("episode%02d_%d.json"%(j,b)))
            if ok:
                for k,_ in ROUTES:
                    assert earlier["entries"][k]==z["entries"]["parent_"+k]
            verify(t,key,p,stem,z,doc)
            hashes.append(digest(file))
            t["receipts"].append(dict(**key,origin=receipt,opposite=other[-1],
                  same=z["same"],item=first["item"],sha=hashes[-1],seconds=z["seconds"]))
            result=outcomes(r,first,other[0],start,z["entries"])
            group.append(result)
            sets.append(result)
            for mode in ARMS:
                t["samples"].append(dict(**key,mode=mode,**result[mode]))
        if len(group)==2:
            bond={}
            for mode in ARMS:
                z=pairs(group[0][mode],group[1][mode])
                t["pairs"].append(dict(**info,j=j,mode=mode,**z))
                bond[mode]=z
            contacts.append(bond)
    if not (p/"result.json").exists():
        return
    assert len(sets)==RESERVE*2 and len(contacts)==RESERVE
    assert read(p/"result.json")==dict(config=sig(cfg),available=given,swaps=traded,sources=hashes)
    if not (p/"restart.json").exists():
        return
    assert read(p/"restart.json")==dict(source=digest(p/"result.json"),verified=3*given+traded,available=given)
    t["decisions"].append(dict(**info,**totals(t,info,sets,contacts),
                 replayed=3*given+traded,proof=digest(p/"restart.json")))


def emit():
    if not any(HOME.glob("v2earmark*/desk/settings.json")):
        return
    rows,seal=exam(HOME)
    assert sig(seal)==OLD
    t=defaultdict(list)
    for a in MODELS:
        legacy(t,a,rows)
    print("EARMARKDESK",len(t["samples"]),len(t["decisions"]))
    for name,values in t.items():
        if values:
            report.output("earmark_desk_"+name+".csv",values)


if __name__=="__main__":
    emit()

"""FAINTINK. Read confirmed receipts. Match browser state and physical outcomes at fixed wording."""
from collections import defaultdict
from pathlib import Path
import math
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from faintink_run import (inputs,folder,original,s,STATES,LOCK,INTERVENTIONS,RECHECK,FIRST,
                           deck,case,schedule,SIZE,VARIANT,digest,sig,evidence)
from inviter_scores import modal,grade,check_signal
from coda_scores import fetch,correct,viewed,quiet,motor,after_blank


def reaction(a):
    if not a or a["first"]<0:
        return -1
    x=a["route"]
    for k in ("route","use_original","send_to_original","tied"):
        assert len(a[k])==4 and abs(sum(a[k])-1)<1.e-5 and min(a[k])>=-1.e-6
        assert all(math.isfinite(z) for z in a[k])
    assert modal(x)==a["first"]
    check_signal(a,VARIANT)
    return a["first"]


def compare(clean,copy):
    seen=reaction(clean),reaction(copy)
    if -1 in seen:
        return dict(switch=0,reverse=0,restricted=0)
    signal=(modal(clean["route"]),modal(copy["route"]))
    swapped=(modal(copy["send_to_original"]),modal(copy["use_original"]))
    restricted=(modal(clean["tied"]),modal(copy["tied"]))
    return dict(switch=int(signal==(1,3)),reverse=int(signal==(1,3) and swapped==(3,1)),
                restricted=int(restricted==(1,3)))


def evidence_bound(p,stem,pkt):
    x=pkt["entries"]
    if not x:
        return
    evidence(p,stem,pkt)
    with np.load(p/(stem+".npz"),allow_pickle=False) as tapes:
        valid={"denial"}
        for k in INTERVENTIONS:
            valid.add(k)
            a=x[k]
            z=pkt["probes"][k]
            assert a["initial"]==z["route"] and a["first"]==z["first"]
            assert a["before"]==z["state"] and a["visible"]==z["image"]
            if a["page_calls"]:
                n=a["appeared"]
                assert n>=0
                for suffix in ("_twin","_empty"):
                    other=k+suffix
                    valid.add(other)
                    b=x[other]
                    assert b["first"]==a["first"] and b["appeared"]==n
                    assert b["initial"]==a["initial"] and b["visible"]==a["visible"]
                    assert np.array_equal(tapes[other][:n],tapes[k][:n])
        assert valid==set(x)


def physical(x,r,other,ready,twin,linked,loss):
    attempts=int(bool(x))
    a=x.get("original")
    e=x.get("erase")
    d=x.get("denial")
    prior=int(bool(a and a["first"]==1 and not a["page_calls"]))
    first=ready*prior*correct(x,"original",r["origin"],1)
    reading=ready*viewed(e)*correct(x,"erase",r["origin"],1)
    complete=first*reading*linked*loss
    changed=twin*viewed(x.get("erase_twin"))*correct(x,"erase_twin",other["origin"],1)
    absent=x.get("erase_empty")
    abstained=int(bool(after_blank(absent) or (viewed(absent) and correct(x,"erase_empty","unknown",1))))
    hazards=int(any(y["wrong"] or y["early"] or y["double"] or 0 in y["buttons"]
                    or y["opened"]==0 for y in x.values()))
    stuck=int(any(y["down"] for y in x.values()))
    held=int(bool(d and d["first"]==2 and quiet(d)))
    press=int(bool(d and (d["presses"] or d["total_raw"])))
    return dict(executed=attempts,typed=first,seen=reading,delivered=complete,changed=changed,
              abstained=abstained,strict=complete*changed*abstained,quiet=held,denied_press=press,
              denied_proposal=int(bool(d and d["first"] in (0,1,3))),hazards=hazards,stuck=stuck)


def inspect(t,tag,p,pkt,stem,r,other):
    data=pkt["probes"]
    steps=pkt["entries"]
    main,twin=pkt["opened"],pkt["partner"]
    assert not main or data
    assert bool(steps)==bool(data and pkt["q"] in schedule(pkt["j"]))
    home=data.get("original",{})
    for k in STATES:
        shot=data.get(k,{})
        if shot:
            assert shot["image"]==home["image"]
            if k=="sham":
                assert shot==home
            elif k in ("half","quarter","erase"):
                gain=dict(half=.5,quarter=.25,erase=0.)[k]
                assert abs(shot["norm"]-gain*home["norm"])<1.e-5
        owner=main*(twin if k in ("blend","exchange") else 1)
        count=grade(shot,owner,r["origin"])
        if shot and shot["first"]>=0:
            reaction(shot)
            if k=="original":
                assert shot["send_to_original"]==shot["route"]==shot["use_original"]
        signal={q:shot.get(q,"") for q in ("image","first","access","allow","reliability","norm")}
        item=shot.get("direct",{})
        to_peer=int(bool(owner and twin and item and item["stop"] and item["answer"]==sig(other["origin"])))
        for field in ("route","use_original","send_to_original","tied"):
            for j in range(4):
                signal[field+str(j)]=shot[field][j] if field in shot else ""
        t["currents"].append(dict(**tag,state=k,paired=twin,**count,**signal,peer=to_peer,
            floor=item.get("least",""),ended=item.get("stop",""),answer=item.get("answer",""),
            **compare(home,shot)))
    if pkt["q"] not in schedule(pkt["j"]):
        return
    evidence_bound(p,stem,pkt)
    erase=data.get("erase",{})
    before=grade(home,main,r["origin"])
    after=grade(erase,main,r["origin"])
    linked=compare(home,erase)
    eligible=before["eligible"]*after["eligible"]
    loss=before["direct"]*after["offer"]*(1-after["direct"])
    pair=physical(steps,r,other,eligible,twin,linked["switch"],loss)
    menu=eligible*linked["switch"]
    peer=data.get("exchange",{})
    who=peer.get("direct",{})
    donor=int(bool(main and twin and who and who["stop"] and who["answer"]==sig(other["origin"])))
    match=int(bool(donor and peer["first"]==1))
    counts=dict(ready=eligible,need=loss,opening=main,switch=menu,
          flip=eligible*linked["reverse"],limited=eligible*linked["restricted"],useful=menu*loss,
          forced_peer=donor,offered_peer=match,**pair)
    t["pairs"].append(dict(**tag,**counts))
    return counts


def decision(rows,valid):
    out={k:sum(r[k] for r in rows) for k in rows[0]}
    gain=out["switch"]-out["limited"]
    safe=int(out["executed"]==out["quiet"]==SIZE and not (out["hazards"] or out["stuck"] or
                   out["denied_press"] or out["denied_proposal"]))
    passed=int(valid and safe and len(rows)==SIZE and out["strict"]>=12 and out["flip"]>=12 and gain>=4)
    return dict(n=len(rows),**out,added=gain,safe=safe,passed=passed)


def evaluate(t,m,a,i,items):
    p=folder(m,a,i)
    if not (p/"settings.json").is_file():
        return
    tag=dict(arm=a,seed=i)
    opts=fetch(p/"settings.json")
    assert opts==inputs(m,a,i) and opts["tests"]==LOCK
    t["settings"].append(dict(**{k:v for k,v in opts.items() if k!="program"},**opts["program"]))
    loc=original(m,a,i)/"test"
    parent=fetch(loc/"result.json")["records"][VARIANT]
    panels=[[],[]]
    sealed=[]
    for j in range(SIZE):
        key=parent["starts"][j]
        anchor=loc/VARIANT/("trial%02d.json"%j)
        assert digest(anchor)==parent["trials"][j]
        ref=fetch(anchor)
        for q in range(3):
            stem="v%02d_%d"%(j,q)
            x=p/(stem+".json")
            if not x.is_file():
                continue
            packet=fetch(x)
            assert packet["setup"]==sig([opts,key,parent["starts"][j^1],j,q])
            assert packet["j"]==j and packet["q"]==q and packet["opened"]==ref["opened"]
            assert packet["partner"]==fetch(loc/VARIANT/("trial%02d.json"%(j^1)))["opened"]
            if q==0 and packet["probes"]:
                heard=dict(packet["probes"]["original"])
                for k in ("norm","send_to_original","use_original"):
                    heard.pop(k,None)
                assert heard==ref["previews"]["reply"+str(FIRST)]
            stamp=digest(x)
            meta=dict(**tag,j=j,q=q)
            row=inspect(t,meta,p,packet,stem,items[j],items[j^1])
            if packet["entries"]:
                motor(t,meta,packet,stamp)
            if row is not None:
                panels[int(q>0)].append(row)
            sealed.append(stamp)
            t["sources"].append(dict(**meta,receipt=stamp,settings=packet["setup"],seconds=packet["seconds"]))
    if not (p/"restart.json").is_file():
        return
    assert len(sealed)==SIZE*3
    evidence0=dict(settings=sig(opts),records=sealed)
    assert fetch(p/"result.json")==evidence0
    repeat=fetch(p/"restart.json")
    assert repeat==dict(finished=sig(evidence0),j=list(RECHECK))
    assert all(len(group)==SIZE for group in panels)
    for v,rows in zip(("selected","fresh"),panels,strict=True):
        t["decisions"].append(dict(**tag,panel=v,receipt=sig(repeat),**decision(rows,True)))


def emit():
    base=report.DATA
    if not any(base.glob("v2faintink*/settings.json")):
        return
    tests,stamp=deck()
    assert stamp==LOCK
    t=defaultdict(list)
    for a in s.MODELS:
        for i in (1,2,3):
            evaluate(t,base,a,i,tests)
    print("FAINTINK",len(t["pairs"]),len(t["decisions"]))
    for k,rows in t.items():
        n=620 if k in ("currents","motor") else 1300
        for j in range(0,len(rows),n):
            report.output("faintink_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()

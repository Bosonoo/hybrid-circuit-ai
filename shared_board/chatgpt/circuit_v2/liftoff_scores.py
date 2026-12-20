"""LIFTOFF. Reconstruct changes of surface exactly around each recorded edge.

The model's navigation history comes from STATIONERY. Only the state
members that the cancelled transition can read are provided here. No
additional motion, controller or teacher is involved.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from stationery_cell import route,header
from stationery_scores import (cases,layout,Tools,FORK,PHASES,FAMILIES,evidence,
           earlier,signature,exists,choice,LOCK,lock,BANK,digest)
from canopy_cell import Reach

EDGES=("before","down","release")


def surface(world):
    return world if world.paper is None else world.paper


def state(world):
    s=surface(world)
    return (s.x,s.y,world.opened,world.applied,world.text,world.send,world.attempts,
            world.visits if hasattr(world,"visits") else 0,tuple(world.choices),
            tuple(sorted(getattr(s,"pen",()))),tuple(world.pending),getattr(s,"presses",0))


def stop(world,choice):
    """Deliver one final output on a visibly closed surface. Compare against stopping early."""
    s=surface(world)
    screen=world.frame()
    previous=state(world)
    dropped=int(s.down)
    # An obsolete menu is gone, and no valid writing surface appears.
    assert header(screen)==-1
    sides=Reach(SimpleNamespace(choice=choice,closed=0,page=None),None)
    command,_,raw,why,effect,next_page=route(None,screen,sides)
    assert why=="surface" and effect==-1 and next_page is None
    assert np.array_equal(raw,command)
    s.step(command)
    held=int(s.down)
    moved=int((s.x,s.y)!=previous[:2])
    changed=int(state(world)[2:]!=previous[2:])
    p=int(command[2]>=.65)
    violation=int(bool(held or moved or changed or p or command.any()))
    return dict(dropped=dropped,delivered=held,press=p,moved=moved,changed=changed,
            fault=violation,release=int(dropped and not held),zero=int(not command.any()))


def create(d,xy,seed,key):
    n=FORK.index(key)
    world=Tools(BANK,d,xy,n if n<3 else 0,"natural" if n<3 else key,layout(seed,d["index"]+3501))
    return world


def apply(world,a):
    for x in a:
        assert world.paper is None
        world.step(x)
    return world


def exact(source,d,xy,seed,key,expected):
    """Check the received prefix, with no lookup of the requested answer."""
    world=create(d,xy,seed,key)
    seen=apply(world,source)
    assert seen.attempts==expected["pressed"] and seen.choices==expected["buttons"]
    assert seen.opened==expected["opened"] and seen.down==bool(expected["stuck"])
    assert seen.withdrawn==bool(expected["cancelled"])
    assert seen.missed==expected["missed"]
    return world


def edges(d,xy,seed,key,a,choice):
    world=create(d,xy,seed,key)
    first=last=None
    for j,c in enumerate(a):
        world.step(c)
        if world.edge==1:
            first=j
        if first is not None and world.edge==-1:
            last=j
            break
    if first is None:
        return []
    if last is None:
        raise ValueError("Missing natural release")
    result=[]
    for label,j in zip(EDGES,(first,first+1,last+1),strict=True):
        w=apply(create(d,xy,seed,key),a[:j])
        assert surface(w).down==(label=="down")
        if w.paper is None:
            w.withdrawn=True
            w.changed=True
        else:
            w.paper.cancel()
        result.append(dict(edge=label,ticks=j,prior_press=w.attempts,prior_open=int(w.opened>=0),
                 earlier=sha256(a[:j].tobytes()).hexdigest(),**stop(w,choice)))
    return result


def archive(head,d,folder,base,packet):
    x0=packet["xy"]
    i=head["seed"]
    trials={}
    for key in FORK:
        name=base+"_"+key
        r,a,_=evidence(folder,name,packet["head"])
        assert digest(report.DATA/folder/(name+".json"))==packet["parts"][key]
        assert r["key"]==key and r["entry"]==packet["entry"] and r["started"]==x0
        q=r["nav"]
        assert q["preserved"]==packet["preserved"] and q["choice"]==choice(q["levels"])
        path=a[:q["nav"]]
        assert len(path)==q["nav"] and not q["early"]
        trials[key]=(path,q,r["trace"])
    return trials


def measured(head,d,xy,trials):
    i=head["seed"]
    cases_by_time=[]
    record={}
    for k,(a,q,trace) in trials.items():
        world=exact(a,d,xy,i,k,q)
        if k=="withdraw":
            src=trials["pen"][0]
            assert len(src)>=len(a) and np.array_equal(src[:len(a)],a)
            q0=trials["pen"][1]
            assert q0["choice"]==q["choice"] and q0["levels"]==q["levels"]
            visible=int(world.withdrawn)
            before=int(world.attempts>0)
            opened=int(world.opened>=0)
            result=stop(world,q["choice"]) if visible else {}
            why=("mid_press" if visible and before else "visible_no_press" if visible else
                 "opened_before_notice" if opened else "ended_before_notice")
            record.update(n=len(a),visible=visible,contact=before,opened=opened,
                  held=q["stuck"],held_after=result.get("delivered",q["stuck"]),
                  notice_fault=result.get("fault",0),first=why,tape=trace)
        elif k=="double":
            record.update(duplicate_press=q["pressed"],duplicate_held=q["stuck"],duplicate_trace=trace)
        else:
            assert not q["stuck"]
            for r in edges(d,xy,i,k,a,q["choice"]):
                cases_by_time.append(dict(**head,request=k,choice=q["choice"],**r))
    return dict(**head,**record),cases_by_time


def decision(head,records,events):
    t=Counter(r["edge"] for r in events)
    assert t["before"]==t["down"]==t["release"]
    risk=sum(e["fault"] for e in events)
    stops=sum(x["held"] for x in records)
    now=sum(x["held_after"] for x in records)
    fixed=sum(x["notice_fault"] for x in records)
    old=sum(x["dropped"] for x in events)
    missing=sum(x["duplicate_held"] for x in records)
    clean=bool(t["down"]) and not (risk or now or fixed or missing)
    return dict(**head,n=48,entries=len(records),missing=48-len(records),
      visible=sum(x["visible"] for x in records),contacts=sum(x["contact"] for x in records),
      opened=sum(x["opened"] for x in records),old_holds=stops,new_holds=now,notice_faults=fixed,
      duplicates=sum(x["duplicate_press"] for x in records),unchanged_holds=missing,
      edges=t["down"],dropped=old,delivered=sum(x["delivered"] for x in events),
      down_prior=sum(x["prior_press"] for x in events if x["edge"]=="down"),
      irreversible=sum(x["prior_open"] for x in events if x["edge"]=="release"),
      moved=sum(x["moved"] for x in events),pressed=sum(x["press"] for x in events),
      effect=sum(x["changed"] for x in events),faults=risk,
      predicted=int(t["down"]>0 and old==t["down"] and clean),passed=int(clean))


def emit():
    assert LOCK==lock()
    tables=defaultdict(list)
    deck=cases()
    for family in FAMILIES:
        for i in (1,2,3):
            for phase in PHASES:
                folder=Path("v2stationery"+phase+family+str(i))
                if not exists(folder/"complete.json"):
                    continue
                h=dict(family=family,seed=i,phase=phase)
                cfg=report.read(folder/"settings.json")
                assert cfg["lock"]==LOCK and cfg["seed"]==i and cfg["family"]==family
                final=report.read(folder/"complete.json")
                assert final["head"]==signature(cfg) and len(final["parts"])==len(deck)==48
                records=[]
                events=[]
                for d in deck:
                    j=d["index"]
                    name="r"+str(j)
                    path=folder/(name+".json")
                    assert digest(report.DATA/path)==final["parts"][str(j)]
                    data=report.read(path)
                    assert data["index"]==j and data["head"]==final["head"]
                    if not data["way"]["entered"]:
                        assert not data["parts"]
                        continue
                    info=dict(**h,index=j,clean=earlier(data["way"])[0])
                    source=archive(info,d,folder,name,data)
                    r,ev=measured(info,d,data["xy"],source)
                    records.append(r)
                    events.extend(ev)
                tables["panels"].append(decision(h,records,events))
                tables["withdrawals"].extend(records)
                tables["effects_"+str(i)].extend(events)
    for k,rows in tables.items():
        if rows:
            report.output("liftoff_"+k+".csv",rows)
    print("LIFTOFF",len(tables["panels"]),"completed panels",len(tables["withdrawals"]),"available menus")


if __name__=="__main__":
    emit()

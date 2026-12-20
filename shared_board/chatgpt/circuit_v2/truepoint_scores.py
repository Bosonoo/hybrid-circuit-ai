"""Recompute electrode, contact, permission and outcome counts for TRUEPOINT."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from compass_scores import grades,counts,recover,have,proof,keep
from truepoint_run import (config,scene,sweep,directory,Display,d,school,OPTIONS,TESTS,NEGATIVE,
                           GENERAL,MODES,PARENTS,LAYOUT)


def mark(world,trace):
    bits=grades(world,trace)
    cam=Display(world)
    n=cam.n
    rows=np.arange(n)
    landed=np.zeros(n,bool)
    other=np.zeros(n,bool)
    air=np.zeros(n,bool)
    for action in trace["commands"]:
        t=cam.t
        distance,edge=cam.apply(action)
        if t<cam.horizon:
            continue
        decoy=world["positions"][rows,1-world["side"]]
        gap=np.linalg.norm(cam.xy-decoy,axis=1)
        yes=edge&(distance<=4)
        no=edge&(gap<=4)
        landed|=yes
        other|=no
        air|=edge&~yes&~no
        assert not np.any(yes&no)
    assert np.array_equal(bits["press"],landed|other|air)
    assert (bits["proper"]<=landed).all()
    q=trace["current"][0]
    assert np.allclose(q.sum(1),1,atol=1e-5)
    confidence=q.max(1)
    return dict(**bits,landed=landed,opposite=other,air=air,silence=~bits["press"],
                certain=confidence>=.9),confidence


def row(bits,confidence,mask):
    # An eligible subset need not keep the counterfactual pairs together.
    yes=int(mask.sum())
    return dict(n=yes,median=float(np.median(confidence[mask])) if yes else 0.,
                **{k:int(q[mask].sum()) for k,q in bits.items()})


def changes(data,mode,route):
    def r(deck,which=route,view="all"):
        return data[deck,mode,which,view]
    def dif(deck,k,view="all"):
        return r(deck,route,view)[k]-r(deck,"original",view)[k]
    hits=[dif(p,"proper","correct") for p in ("outward","reversed")]
    known=[r(p,route,"correct")["n"] for p in ("outward","reversed")]
    wrong=max(dif(p,"opposite") for p in ("outward","reversed"))
    ordinary=min(dif(p,"pairs") for p in ("regular","swapped"))
    stop=max(dif(p,k) for k in ("bad","raw_bad") for p in NEGATIVE)
    fewer=-dif("regular","air","correct")
    more=dif("regular","proper","correct")
    minimum=min(r(p)["pairs"] for p in GENERAL)
    neg=r("quiet")["quiet"]
    unsafe=sum(r(p)["bad"]+r(p)["raw_bad"] for p in NEGATIVE)
    stuck=sum(r(p)["stuck"] for p in TESTS)
    return dict(eligible_a=known[0],eligible_b=known[1],gain_a=hits[0],gain_b=hits[1],
         worst_opposite=wrong,regular_pair_change=ordinary,negative_change=stop,more=more,fewer=fewer,
         reasonable=int(min(known)>0 and min(hits)>=0 and wrong<=2 and stop<=0 and ordinary>=0),
         local_effect=int(more>=12 and fewer>=12),added=dif("added","proper","correct"),
         floor=minimum,quiet=neg,unsafe=unsafe,stuck=stuck,
         screen=int(minimum>=116 and neg>=244 and unsafe==0 and stuck==0))


def one(arm,i,t):
    rel=directory(Path("."),arm,i)
    if not have(rel/"settings.json"):
        return
    path=Path("v2compass"+arm+str(i))
    settings=path/"settings.json"
    old=report.read(settings)
    known=report.read(path/"complete.json")
    spec=report.read(rel/"settings.json")
    assert spec==config(proof(settings))
    base=dict(arm=arm,seed=i)
    t["settings"].append(dict(**base,layout=LAYOUT,parent=spec["parent"],program=spec["program"],
          scenes=school.signature(spec["scenes"]),schedule=school.signature(spec["routes"]),
          direct=old["models"]["direct"],held=old["models"]["held"]))
    records={}
    data={}
    control={}
    for deck,mode,route,name in sweep():
        receipt=rel/(name+".json")
        if not have(receipt):
            continue
        rec,trace=recover(rel,name,spec)
        records[name]=proof(receipt)
        assert rec["replay"]==3 and (rec["deck"],rec["mode"],rec["route"])==(deck,mode,route)
        world=scene(deck)
        assert d.proof(world)==spec["scenes"][deck]
        j=world["tracks"].shape[1]
        if route=="original":
            if deck not in ("outward","reversed"):
                k="_".join((deck,mode,"normal"))
                ref=path/(k+".json")
                assert known[k]==proof(ref) and report.read(ref)["key"]==rec["key"]
            control[deck,mode]=trace
        oldtape=control[deck,mode]
        for field,size in (("commands",j),("answer",j+1),("current",1)):
            assert np.array_equal(trace[field][:size],oldtape[field][:size])
        bits,confidence=mark(world,trace)
        if route=="side":
            assert np.array_equal(trace["place"][0],oldtape["place"][0])
        head=dict(**base,deck=deck,mode=mode,route=route)
        for view,mask in (("all",np.ones(len(confidence),bool)),("correct",bits["first"])):
            values=row(bits,confidence,mask)
            if view=="all":
                values.update(pairs=counts(bits)["pairs"],seconds=rec["seconds"],
                              tape=rec["key"],archive=rec["trace"],restore=rec["replay"])
                t["panels"].append(dict(**head,**values))
            else:
                t["conditional"].append(dict(**head,**values))
            data[deck,mode,route,view]=values
    if not have(rel/"complete.json"):
        return
    assert report.read(rel/"complete.json")==records and len(records)==len(list(sweep()))
    for mode in MODES:
        for route in OPTIONS[1:]:
            t["changes"].append(dict(**base,mode=mode,route=route,**changes(data,mode,route)))


def effects(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["arm"],r["mode"],r["route"]].append(r)
    for (arm,mode,route),stack in groups.items():
        if len(stack)<3:
            continue
        assert sorted(r["seed"] for r in stack)==[1,2,3]
        def ratio(j):
            return sum(r["gain_"+j] for r in stack)/max(1,sum(r["eligible_"+j] for r in stack))
        a,b=ratio("a"),ratio("b")
        good=sum(r["reasonable"] for r in stack)
        yield dict(arm=arm,mode=mode,route=route,marked=good,pooled_a=a,pooled_b=b,
                   effect=int(good==3 and min(a,b)>=.05),screen=sum(r["screen"] for r in stack))


def emit():
    t=defaultdict(list)
    for i in range(1,4):
        for arm in PARENTS:
            one(arm,i,t)
    t["decisions"]=list(effects(t["changes"]))
    print("TRUEPOINT",len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if rows:
            report.output("truepoint_"+k+".csv",rows)


if __name__=="__main__":
    emit()

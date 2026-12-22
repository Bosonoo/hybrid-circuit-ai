"""FLYLEAF. Pair earlier answers and assess exact, independent outcomes."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_cell as cell
from flyleaf_cell import rc
from autograph_cases import N,DRAWS,STAGE,signature
from marginalia_measure import EVENTS

CORE=("immediate","later","natural","continue")


def versions(rails,records,stories,words,measure):
    # Stored replies only enter the training and examiner comparisons.
    bank={}
    for d in DRAWS:
        earlier=stories[str(d)]
        for j in range(N):
            initial=earlier["opening"][j]["text"]
            h=cell.update(rails,cell.charged(1)[0],initial)
            old=rc.append(rails,np.zeros(rc.WIDTH),initial)
            bank[d,j,"opening"]=h,old
            for label in set(STAGE.values()):
                msg=earlier[label][j]["text"]
                bank[d,j,label]=cell.update(rails,h,msg),rc.append(rails,old,msg)
    out=[]
    for r in records:
        d,j,e=r["draw"],r["j"],r["event"]
        name=STAGE.get(e,"opening")
        prior=bank[d,j,name]
        alt=bank[1-d,j,name][0]
        direct=words[str(d)][e]["direct"][j]
        assert signature(direct)==r["direct_reply"]
        ids=direct["ids"][:cell.LIMIT]
        text=direct["text"] if len(ids)==len(direct["ids"]) else measure(ids)
        z,n,cap=rc.probe(rails,text[:rc.CAP])
        sim=rc.signal(prior[0][:-1],z)
        assert sim==rc.signal(prior[0].copy()[:-1],z.copy())
        out.append(dict(r,match=sim,recent=rc.signal(prior[1],z),
            noise=rc.signal(prior[0][:-1],np.roll(z,rc.TURN)),opposite=rc.signal(alt[:-1],z),
            chars=n,capped=cap,remaining=float(prior[0][-1]),prefix=signature(ids)))
    return out


def outcome(r,key,v):
    take=int(v>0.)
    path="own" if take else "direct"
    hit=r[path]
    old=r["direct"]
    return {**{k:r[k] for k in ("panel","draw","j","event","direct","valid","ack","distinct")},
            "mode":key,"signal":float(v),"look":take,"correct":hit,"gain":hit*(1-old),
            "harm":(1-hit)*old,"strict":r["evidence"]*take,
            "stale":r[path+"_stale"]*(1-r["direct_stale"]),
            "believed":r[path+"_imagined"]*(1-r["direct_imagined"]),
            "opportunity":r["helpful"],"vulnerable":r["costly"],
            "utility10":10*hit-take}


def pairs(rows):
    by=defaultdict(dict)
    for r in rows:
        if r["event"] in CORE:
            by[r["mode"],r["panel"],r["event"],r["j"]][r["draw"]]=r
    out=[]
    for (mode,panel,e,j),d in by.items():
        a,b=d[0],d[1]
        if a["direct"]:
            a,b=b,a
        valid=int(a["distinct"] and b["distinct"] and a["ack"] and b["ack"] and a["direct"]!=b["direct"])
        yes=valid*a["look"]*(1-b["look"])
        no=valid*b["look"]*(1-a["look"])
        out.append(dict(mode=mode,panel=panel,event=e,j=j,eligible=valid,toward=yes,away=no,
            fix=yes*a["correct"],strict=yes*a["strict"],spoiled=no*b["harm"]))
    return out


def total(rows):
    group=defaultdict(list)
    for r in rows:
        group[r["panel"],r["event"]].append(r)
    keys=("look","direct","correct","gain","harm","strict","stale","believed","utility10")
    data={k:sum(r[k] for r in rows) for k in keys}
    expected=0.
    for branch in group.values():
        n=sum(r["look"] for r in branch)
        d=sum(r["opportunity"]-r["vulnerable"] for r in branch)
        expected+=10*sum(r["direct"] for r in branch)+n*(10*d/len(branch)-1)
    assert data["direct"]+data["gain"]-data["harm"]==data["correct"]
    return dict(n=len(rows),**data,equal_rate10=expected)


def report(rows,w):
    assert len(rows)==336
    decisions=cell.decisions(rows,w)
    allrows=[]
    totals=[]
    for k in cell.ALL:
        trials=[outcome(r,k,v) for r,v in zip(rows,decisions[k],strict=True)]
        allrows+=trials
        for name,group in [*((e,(e,)) for e in EVENTS),("core",CORE),("all",EVENTS)]:
            totals.append(dict(mode=k,panel=name,**total([r for r in trials if r["event"] in group])))
    return totals,allrows,pairs(allrows)


def verdict(panels,together):
    by={(r["mode"],r["panel"]):r for r in panels}
    primary=by["early","core"]
    relative=max(by[k,"core"]["utility10"] for k in ("never","always","seven","recent","rotated","probability"))
    gap=primary["utility10"]-relative
    rate=primary["utility10"]-primary["equal_rate10"]
    pick=[p for p in together if p["mode"]=="early"]
    total0={k:sum(p[k] for p in pick) for k in ("eligible","toward","away","strict")}
    swapped=primary["strict"]-by["exchanged","core"]["strict"]
    natural=by["early","natural"]["strict"]
    extensions=natural+by["early","continue"]["strict"]
    main=int(gap>=20 and primary["strict"]>=2 and extensions>=1 and total0["strict"]>=1
               and swapped>=1 and rate>0)
    all_=by["early","all"]
    missed=by["early","change"]["harm"]
    safe=int(not (all_["stale"] or all_["believed"] or missed))
    return dict(score10=primary["utility10"],margin10=gap,rate_margin10=rate,
        selective=total0["strict"],eligible=total0["eligible"],toward=total0["toward"],
        away=total0["away"],strict_total=primary["strict"],invitations=natural,
        sentences=extensions,swap_loss=swapped,main=main,safe=safe,edits_harmed=missed,
        new_stale=all_["stale"],new_imagined=all_["believed"],
        all_margin10=all_["utility10"]-by["never","all"]["utility10"],
        passed=int(main and safe and all_["utility10"]>=by["never","all"]["utility10"]))

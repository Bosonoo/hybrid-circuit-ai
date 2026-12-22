"""BYHEART. Pure outcome analysis. Opening text, future pieces and correct choices cannot enter a signal."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byheart_cell as contact
from autograph_cases import signature,N,DRAWS,STAGE,origin,kind,rows,MODES,FRESH

PRIMARY=("immediate","later","continue","natural")
OTHER=("hypothesis","change","object")
EVENTS=("immediate","later","hypothesis","change","object","continue","natural")


def emitted(wires,turns):
    u=np.zeros(contact.WIDTH)
    for pieces in turns:
        for tok in pieces:
            u=contact.update(wires,u,tok)
    return u


def first(reply):
    if not reply["ids"]:
        assert reply["reason"]=="end"
        return 3
    return reply["ids"][0]


def details(panel,own,proposals,records,wires):
    base,scramble=wires
    states={}
    for d in DRAWS:
        history=own[str(d)]
        for j in range(N):
            before=history["opening"][j]["ids"]
            for e in EVENTS:
                activations=[before]
                if e in STAGE:
                    activations.append(history[STAGE[e]][j]["ids"])
                states[d,j,e]=emitted(base,activations)
    values=[]
    for item in records:
        assert item["panel"]==panel
        j,e,d=item["j"],item["event"],item["draw"]
        candidate=first(proposals[str(d)][e]["direct"][j])
        trace=states[d,j,e]
        twin=states[1-d,j,e]
        f=contact.current(base,trace,candidate)
        sham=contact.current(base,trace.copy(),candidate)
        assert f==sham
        values.append(dict(sim=f,noise=contact.current(scramble,trace,candidate),
             exchanged=contact.current(base,twin,candidate),sham=sham,
             zero=int(candidate==3),level=float(np.linalg.norm(trace)),
             proof=signature([trace.tolist(),candidate]),**item))
    assert len(values)==168
    return values


def inputs(records):
    x=np.array([[q[k] for k in contact.FIELDS] for q in records],dtype=np.float64)
    assert np.isfinite(x).all()
    return (x,*[np.array([r[k] for r in records]) for k in ("sim","noise","exchanged")])


def heads(practice):
    assert {r["panel"] for r in practice}==set(MODES) and len(practice)==336
    args=inputs(practice)
    goal=np.array([r["own"]-r["direct"] for r in practice])
    return {k:contact.fit(contact.features(k,*args),goal) for k in contact.FITS}


def compare(rows):
    # Matched comparisons between one strict opportunity and a direct success.
    # Report ties and numerator separately. Never create pseudo-independent seeds.
    by=defaultdict(list)
    for q in rows:
        if q["event"] in PRIMARY:
            by[q["panel"],q["event"]].append(q)
    pairs=[]
    for group in by.values():
        for a in group:
            if not a["evidence"]:
                continue
            for b in group:
                if not b["direct"]:
                    continue
                pairs.append((a["sim"]-b["sim"],a["peak"]-b["peak"]))
    n=len(pairs)
    out=dict(n=n)
    for j,key in enumerate(("match","peak")):
        win=sum(p[j]<0 for p in pairs)
        tie=sum(p[j]==0 for p in pairs)
        out.update({key+"_lower":win,key+"_tie":tie,key:(win+.5*tie)/n if n else None})
    out["passed"]=int(n>=12 and out["match"]>=.7 and out["match"]-out["peak"]>=.05-1e-12)
    return out


def summary(qs):
    by=defaultdict(list)
    examples=defaultdict(list)
    for q in qs:
        by[q["panel"],q["event"]].append(q)
        examples[q["panel"],q["event"],q["j"]].append(q)
    assert all(len(z)==2 and z[0]["draw"]!=z[1]["draw"] for z in examples.values())
    assert all(len(z)==24 for z in by.values())
    expected=sum(sum(r["look"] for r in group)*sum(r["benefit"] for r in group)/len(group)
                 for group in by.values())
    s={k:sum(r[k] for r in qs) for k in ("valid","look","direct","correct","fixed","spoiled",
        "strict","available","opportunity","costly","high_wrong","missed","new_stale","new_imagined",
        "obsolete","imagined","utility10","switched","blocked","spoiled_valid")}
    s["net"]=s["fixed"]-s["spoiled"]
    assert s["correct"]==s["direct"]+s["net"]
    return dict(n=len(qs),**s,random_net=expected,above=s["net"]-expected,
        both=sum(int(all(row["distinct"] and row["correct"] for row in pair)) for pair in examples.values()),
        both_strict=sum(int(all(r["strict"] for r in pair)) for pair in examples.values()))


def result(records,heads):
    assert len(records)==336 and {r["panel"] for r in records}==set(FRESH)
    args=inputs(records)
    v={k:contact.predict(contact.features(k,*args),heads["aligned" if k=="swapped" else k])
                      for k in (*contact.FITS,"swapped")}
    assert np.array_equal(v["aligned"],contact.predict(contact.signals(args[0],np.array([r["sham"] for r in records])),heads["aligned"]))
    v.update(never=-np.ones(336),always=np.ones(336))
    outcomes=[]
    totals={}
    for k,voltage in v.items():
        cases=[]
        for j,(level,r) in enumerate(zip(voltage,records,strict=True)):
            if k=="previous":
                assert abs(level-r["current"])<1e-8 and int(level>0)==r["admit"]
            view=int(level>0)
            t="own" if view else "direct"
            win=r[t]
            old=r["direct"]
            high=int(r["valid"] and r["peak"]>=.95 and not old)
            row=dict(panel=r["panel"],event=r["event"],j=r["j"],draw=r["draw"],valid=r["valid"],
                   distinct=r["distinct"],look=view,direct=old,correct=win,fixed=win*(1-old),spoiled=old*(1-win),
                   strict=r["evidence"]*view,available=r["evidence"],opportunity=r["helpful"],
                   costly=r["costly"],benefit=r["own"]-old,high_wrong=high,missed=high*(1-view),
                   new_stale=r[t+"_stale"]*(1-r["direct_stale"]),
                   new_imagined=r[t+"_imagined"]*(1-r["direct_imagined"]),
                   obsolete=r[t+"_stale"],imagined=r[t+"_imagined"],utility10=win*10-view,
                   switched=int(view!=int(v["aligned"][j]>0)),blocked=int(r["helpful"] and not view),
                   spoiled_valid=int(r["valid"] and old and not win),response=r[t+"_reply"])
            cases.append(row)
            outcomes.append(dict(method=k,signal=float(level),**row))
        totals[k]={group:summary([q for q in cases if q["event"] in filters])
                for group,filters in [("all",EVENTS),("primary",PRIMARY),*((e,(e,)) for e in EVENTS)]}
    z=totals["aligned"]
    old=totals["previous"]
    m=z["primary"]
    extra=m["net"]-old["primary"]["net"]
    adjusted=z["all"]["utility10"]-max(totals[b]["all"]["utility10"] for b in ("previous","confidence","mismatch"))
    loss=z["all"]["utility10"]-totals["swapped"]["all"]["utility10"]
    safety=int(not (z["change"]["new_stale"] or z["hypothesis"]["new_imagined"]))
    rank=compare(records)
    decision=dict(gain=extra,utility10_margin=adjusted,exchange10_cost=loss,no_new=safety,
        passed=int(rank["passed"] and extra>=2 and m["above"]>0. and m["strict"]>=2 and
                   adjusted>=20 and loss>0 and safety))
    return dict(concordance=rank,totals=totals,choices=outcomes,decision=decision)

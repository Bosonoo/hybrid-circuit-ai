"""Reconstruct practice and pure examiner controls for FLYLEAFR."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import flyleafr_cases as course
import flyleafr_cell as gate
import flyleaf_measure as first
import flyleaf_cell as old
from autograph_cases import STAGE,rows as lessons,signature,FRESH
from marginalia_measure import asks,EVENTS


def train(tokens):
    practice,_=course.collection()
    lines=[(tokens(s),target) for s,target in practice]
    return {k:gate.fit(lines,k) for k in gate.FIT}


def contrast(tokens,weights):
    _,tests=course.collection()
    results=[]
    for name,both in tests.items():
        for j,pair in enumerate(both):
            p=[tokens(x) for x in pair]
            if name=="order":
                assert Counter(p[0])==Counter(p[1])
            for mode in gate.FIT:
                wire=gate.Charge(weights[mode])
                vals=wire.listen(gate.initial(2),p)
                assert np.array_equal(vals,wire.listen(vals.copy(),p))
                assert np.array_equal(vals,wire.listen(vals.copy(),[[],[]]))
                x,y=vals.tolist()
                if mode in ("counts","sorted") and name=="order":
                    assert abs(x-y)<1.e-10
                later=wire.listen(vals,[tokens("Today is Tuesday.")] * 2)
                results.append(dict(deck=name,j=j,mode=mode,replace=x,consider=y,
                       change=int(x>0),leave=int(y<=0),joint=int(x>0>=y),
                       after=int(later[0]>0>=later[1]),question=signature(p)))
    joint=lambda name,k:sum(r["joint"] for r in results if r["deck"]==name and r["mode"]==k)
    a,b=(joint(k,"ordered") for k in ("unseen","order"))
    floor=max(joint("order",k) for k in ("counts","sorted"))
    score=dict(unseen=a,order=b,ties=floor,transfer=int(min(a,b)>=65 and b>floor))
    return results,score


def replay(tokens,weights):
    """Every owner turn, including the opening request and the question."""
    out={}
    for k in gate.FIT:
        wire=gate.Charge(weights[k])
        tab=out[k]={}
        for v in FRESH:
            prompts=lessons(v)
            for j,case in enumerate(prompts):
                first_score=wire.drive(tokens(case["request"]))
                for e in EVENTS:
                    extra=wire.drive(tokens(case[STAGE[e]])) if e in STAGE else -1.
                    owner=max(first_score,extra)
                    assert owner==max(owner,wire.drive([]))
                    end=wire.drive(tokens(asks(v)[e]))
                    tab[v,j,e]=(owner,max(owner,end))
    return out


def report(rows,params,states,check):
    primary=old.decisions(rows,params)
    scores=primary["early"]
    def lookup(r,mode):
        v,j,e=r["panel"],r["j"],r["event"]
        if mode=="label":
            return 1. if e=="change" else -1.
        if mode=="none":
            return -1.
        if mode=="exchange":
            e={"change":"hypothesis","hypothesis":"change"}.get(e,e)
            mode="ordered"
        return states[mode][v,j,e][-1]

    totals=[]
    trials=[]
    chosen=[]
    for mode in (*gate.ALL,"exchanged","never","always","seven","recent","rotated","probability"):
        if mode in gate.ALL or mode=="exchanged":
            current=np.asarray([lookup(r,"ordered" if mode=="exchanged" else mode) for r in rows])
            active=primary["exchanged"] if mode=="exchanged" else scores
            z=np.where(gate.permission(active,current),1.,-1.)
        else:
            z=primary[mode]
        out=[first.outcome(r,mode,val) for r,val in zip(rows,z,strict=True)]
        trials.extend(out)
        if mode=="ordered":
            chosen=out
        for name,group in [*((e,(e,)) for e in EVENTS),("core",first.CORE),("all",EVENTS)]:
            totals.append(dict(mode=mode,panel=name,**first.total([r for r in out if r["event"] in group])))
    pairs=first.pairs(trials)
    by={(r["mode"],r["panel"]):r for r in totals}
    ren=lambda s:[dict(r,mode="early") if r["mode"]=="ordered" else r for r in s]
    old_gate=first.verdict(ren(totals),ren(pairs))
    assert len(chosen)==336
    prev=[r for r in trials if r["mode"]=="none"]
    assert all(r["look"]<=p["look"] for r,p in zip(chosen,prev,strict=True))
    lost=sum(r["event"] in first.CORE and p["strict"] and not r["strict"]
             for r,p in zip(chosen,prev,strict=True))
    def good(k,e):
        return by[k,e]["correct"]
    def changed(k):
        return good(k,"change")+good(k,"hypothesis")
    swap=changed("ordered")-changed("exchange")
    fixed=good("ordered","change")-good("none","change")
    suggest=good("ordered","hypothesis")-good("none","hypothesis")
    overall=good("ordered","all")-good("none","all")
    extra=int(lost==0 and suggest>=0 and (overall>0 or by["none","change"]["harm"]==0))
    return totals,trials,pairs,dict(**old_gate,**check,lost=lost,retained=extra,
               changed=fixed,suggest=suggest,wrong_update=48-good("ordered","change"),
               gain_all=overall,exchange_damage=swap,new_pass=int(old_gate["passed"] and
               extra and swap>0 and check["transfer"]))

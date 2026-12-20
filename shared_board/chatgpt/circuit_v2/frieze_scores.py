"""Recover every trip from actual pen commands and compare matched worlds."""
from collections import defaultdict
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from frieze_deck import exams,freeze
from frieze_run import sources,LIMIT,OPTIONS,grade,mark,LOCK,CYCLE
from frieze_fit import load,fit


def have(path):
    return (report.DATA/path).exists()


def evidence(folder,j,cfg):
    path=folder/("trial"+str(j)+".json")
    d=report.read(path)
    a=np.load(report.DATA/path.with_suffix(".npy"),allow_pickle=False)
    assert d["index"]==j and d["setting"]==cfg and d["trace"]==mark(a.tobytes())
    return d,a,mark((report.DATA/path).read_bytes())


def checked(folder,d,cfg):
    r,a,m=evidence(folder,d["index"],cfg)
    x,u,w=grade(d["layout"],d["contacts"],a,r["starts"],r["failed"])
    assert w.n<=LIMIT and mark(w.image.tobytes())==r["image"]
    assert x==r["parts"] and u==r["result"]
    assert r["test"]==d["index"]%6 and r["slot"]<=len(r["starts"])
    strokes=[mark(a[j:j+CYCLE].tobytes()) for j in r["starts"]]
    return r,u,x,strokes,m


def panel(k,mode,t,meta):
    path=Path("v2frieze"+mode+str(k))
    if not have(path/"settings.json"):
        return
    assert report.read(path/"settings.json")==dict(weights=meta["sha"],lock=LOCK,seed=k,arm=mode,
                 files=sources(),limit=LIMIT)
    cfg=mark((report.DATA/path/"settings.json").read_bytes())
    head=dict(seed=k,arm=mode)
    t["settings"].append(dict(**head,receipt=cfg,**sources()))
    sums=[]
    rows=[]
    sequences=[]
    for d in exams():
        j=d["index"]
        if not have(path/("trial"+str(j)+".json")):
            break
        r,u,x,strokes,m=checked(path,d,cfg)
        assert r["mode"]==mode and r["seed"]==k
        sums.append(m)
        row=dict(**head,trip=j,geometry=j//2,agent=d["traveller"],one=d["order"][0],
               two=d["order"][1],three=d["order"][2],**d["layout"],**u,cancel=r["released"],
               replay=r["restored"],slot=r["test"],seconds=r["seconds"],tape=r["trace"],image=r["image"])
        t["trials"].append(row)
        rows.append(row)
        sequences.append(strokes)
        for value in x:
            t["parts"].append(dict(**head,trip=j,**value))
    if not rows:
        return
    complete=have(path/"complete.json")
    if complete:
        assert len(sums)==48 and report.read(path/"complete.json")==dict(setting=cfg,receipts=sums)
    summary=dict(**head,n=len(rows),finished=int(complete),**{key:sum(y[key] for y in rows)
         for key in "all1 all2 travel1 travel2 scene1 scene2 cancel stuck at_end extra presses ticks seconds".split()},
         replayed=sum(y["replay"]==10 for y in rows),timeout=sum(y["ticks"]>=LIMIT for y in rows))
    t["panels"].append(summary)
    if complete:
        return summary,rows,sequences


def decision(base,drift,changed):
    x,old,paths=base
    a=drift[0]
    b,switched,other=changed
    same=sum(o["travel2"]==p["travel2"]==1 for o,p in zip(old,switched,strict=True))
    exact=sum(len(u)==len(v)==6 and u[::2]==v[::2] for u,v in zip(paths,other,strict=True))
    protected=int(not any(s[k] for s in (x,a,b) for k in ("stuck","at_end","extra","timeout")) and
                  min(s[k] for s in (x,a,b) for k in ("cancel","replayed"))==48)
    gain=x["all2"]-a["all2"]
    drop=x["all2"]-b["all2"]
    return dict(seed=x["seed"],previous=a["all2"],actual=x["all2"],wrong=b["all2"],gap=gain,drop=drop,
           traveler=same,exact=exact,protected=protected,close=int(x["all1"]<40),
           expected_gain=int(gain>=12),passed=int(protected and same==48 and drop>=24 and x["all2"]>=44))


def emit():
    assert freeze()==LOCK
    t=defaultdict(list)
    for k in (1,2,3):
        path=Path("v2friezefit"+str(k))/"fit.json"
        if not have(path):
            continue
        doc=report.read(path)
        w,s=load(report.DATA,k)
        y,m=fit(k)
        assert m==doc==s and np.array_equal(w,y)
        t["fits"].append(dict(**{a:v for a,v in doc.items() if a not in ("source","error","feedback")},
             **doc["source"],**{"mse"+str(i):v for i,v in enumerate(doc["error"])},
             **{"feedback"+str(i):v for i,v in enumerate(np.ravel(doc["feedback"]))}))
        arms=[panel(k,z,t,doc) for z in OPTIONS]
        if all(arms):
            t["decisions"].append(decision(*arms))
    for key,value in t.items():
        if value:
            report.output("frieze_"+key+".csv",value)
    print("FRIEZE",len(t["trials"]),"triples",len(t["decisions"]),"decisions")


if __name__=="__main__":
    emit()

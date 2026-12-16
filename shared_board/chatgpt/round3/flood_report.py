"""R3FLOOD. Replay every move of the frozen policy without loading weights."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_world import N,KINDS,SALTS,INSPECT,decode,layout,film,practice,TRAIN,LIMIT,LENGTH
from flood_fit import OUT,UD,TICKS,BATCH,CODE,TAGS,course
from flood_test import SWITCH,RESUME


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p,items):
    with p.open("w",encoding="utf8",newline="") as f:
        o=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        o.writeheader()
        o.writerows(items)


def score(scene,actions,against=False):
    results=[]
    assert len(actions)==N
    for i,code in enumerate(actions):
        j=(i+N//2)%N if against else i
        world=scene.cell[j]
        policy=decode(code,len(world))
        results.append(film(world,scene.depth[j],scene.start[j],policy))
    values={k:np.array([q[k] for q in results],float) for k in results[0]}
    return values


def pairs(x):
    return x.reshape(2,-1).min(0)


def protocol(records,tag,kind):
    standard={"t"+str(t) for t in INSPECT}
    if kind in ("fork","deep"):
        standard.update(("cut","A" if tag[1]=="S" else "S"))
    if kind=="fork":
        standard.update(("donor","change4","change16","change32","change96"))
    assert standard==records.keys()


def thresholds(kind,when):
    ceilings={}
    gates={}
    if when=="t96":
        if kind in ("sealed","empty"):
            gates=dict(still=90)
        elif kind=="fork":
            gates=dict(pair_first=80,pair_exact=70,gain4=50,cost_cut=50)
            ceilings=dict(crash=5)
        else:
            gates=dict(first=90,arrived=85,exact=80)
            if kind=="deep":
                gates["cost_cut"]=50
            ceilings=dict(crash=5)
    elif when=="change96":
        gates=dict(pair_first=80,pair_exact=70)
    elif when=="donor":
        gates=dict(donor=80,loss=50)
    return gates,ceilings


def summarize(record,tag,scene,salt,kind):
    assert record["proof"]==scene.proof()
    trials=record["policy"]
    protocol(trials,tag,kind)
    metrics={rule:score(scene,actions) for rule,actions in trials.items()}
    ans={}
    for rule,d in metrics.items():
        v={k:d[k] for k in ("first","arrived","exact","crash","still","safe")}
        if kind in ("fork","sealed"):
            v={k:t.reshape(2,-1).mean(0) for k,t in v.items()}
        if kind=="fork":
            v["pair_first"]=pairs(d["first"])
            v["pair_exact"]=pairs(d["exact"])
            if rule=="donor":
                g=score(scene,trials[rule],True)
                assert np.array_equal(g["action"],np.roll(metrics[f"t{SWITCH}"]["action"],N//2))
                v["donor"]=pairs(g["first"])
                v["loss"]=pairs(metrics[f"t{SWITCH}"]["first"])-v["pair_first"]
            if rule=="t96":
                v["gain4"]=v["pair_first"]-pairs(metrics["t4"]["first"])
                v["cost_cut"]=v["pair_first"]-pairs(metrics["cut"]["first"])
            if rule in ("cut","t4"):
                assert not v["pair_first"].any()
        if kind=="deep" and rule=="t96":
            v["cost_cut"]=d["arrived"]-metrics["cut"]["arrived"]
        ans[rule]=v
    return metrics,ans


def report(code=CODE):
    torch.set_num_threads(1)
    root=OUT/code
    inputs={(s,k):layout(s,k) for s in SALTS for k in KINDS}
    curves={tag:read(root/(tag+"_fit.json")) for tag in TAGS}
    for i in "123":
        fits=[v for t,v in curves.items() if t[2]==i]
        assert len({v["practice"] for v in fits})==1
        assert max(v["parameters"] for v in fits)/min(v["parameters"] for v in fits)<1.01
        assert course(int(i),"cpu")[2]==fits[0]["practice"]
        for f in "CG":
            assert curves[f+"S"+i]["initial"]==curves[f+"A"+i]["initial"]
    rows=[]
    intervals=[]
    raw={}
    for tag in TAGS:
        fit=curves[tag]
        assert fit["tag"]==tag and fit["seed"]==int(tag[2])
        assert fit["steps"]==UD and fit["batch"]==BATCH and fit["examples"]==TRAIN
        assert fit["ticks"]==TICKS and fit["max_target"]==LIMIT and fit["extent"]==LENGTH
        assert sum(m["n"] for m in fit["curve"])==UD and fit["initial"]!=fit["model"]
        doc=read(root/(tag+"_test.json"))
        assert doc["tag"]==tag and doc["model"]==fit["model"]
        assert set(doc["trials"])=={f"{s}_{k}" for s,k in inputs}
        fail=0
        for (salt,kind),w in inputs.items():
            result=doc["trials"][f"{salt}_{kind}"]
            all_values,rate=summarize(result,tag,w,salt,kind)
            raw[tag,salt,kind]=rate["t96"]
            for when,v in rate.items():
                d=all_values[when]
                unit=len(v["first"])
                rng=np.random.default_rng(salt+429797)
                draws=rng.multinomial(unit,np.full(unit,1./unit),size=2000)
                meta=dict(model=tag[:2],seed=int(tag[-1]),salt=salt,style=kind,when=when)
                values={}
                for name,x in v.items():
                    assert x.shape==(unit,)
                    values[name]=float(100*x.mean())
                    a,z=np.percentile(draws @ x*100/unit,(2.5,97.5))
                    intervals.append(dict(**meta,measure=name,rate=values[name],low=a,high=z))
                bars,maxima=thresholds(kind,when)
                missed=[k for k,m in bars.items() if values[k]<m]
                missed.extend(k for k,m in maxima.items() if values[k]>m)
                fail+=int(bool(missed))
                for col in ("pair_first","pair_exact","gain4","cost_cut","donor","loss"):
                    values.setdefault(col,"")
                rows.append(dict(**meta,**values,moves=d["steps"].mean(),
                      minimum=int(min(d["distance"])),maximum=int(max(d["distance"])),
                      required=int(bool(bars)),passed=int(not missed),failed="|".join(missed)))
        print(tag,fail,"failed conditions",flush=True)
    deltas=[]
    for f in "CG":
        for seed in "123":
            for s,k in inputs:
                a,b=(raw[f+t+seed,s,k] for t in "SA")
                for name in ("pair_first","pair_exact","first","arrived","exact","still"):
                    if name not in a:
                        continue
                    v=a[name]-b[name]
                    n=len(v)
                    g=np.random.default_rng(s+429797)
                    draws=g.multinomial(n,np.full(n,1./n),size=2000)
                    lo,hi=np.percentile(draws @ v*100/n,(2.5,97.5))
                    deltas.append(dict(model=f,seed=seed,salt=s,style=k,key=name,
                                      strongest=100*a[name].mean(),mean=100*b[name].mean(),
                                      gain=100*v.mean(),low=lo,high=hi))
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",intervals)
    write(root/"differences.csv",deltas)


if __name__=="__main__":
    report()

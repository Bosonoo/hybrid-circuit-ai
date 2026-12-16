"""R3FLOODR. Repeat the whole frozen map grade on two new decks."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_report import (layout,KINDS,read,write,summarize,score,thresholds,
                          TICKS,TRAIN,UD,BATCH,LIMIT,LENGTH,course)
from flood_catch import OUT,PREVIOUS,SALTS,TAGS,CODE


def report(code=CODE):
    torch.set_num_threads(1)
    root=OUT/code
    inputs={(s,k):layout(s,k) for s in SALTS for k in KINDS}
    curves={tag:read(OUT/PREVIOUS/(tag+"_fit.json")) for tag in TAGS}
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
            old=score(w,result["original"])
            assert doc["ticks"]==TICKS
            score_now=all_values["t96"]
            for metric in ("first","arrived","exact","still"):
                a,b=score_now[metric],old[metric]
                if kind in ("fork","sealed"):
                    a,b=a.reshape(2,-1).mean(0),b.reshape(2,-1).mean(0)
                rate["t96"]["original_"+metric]=b
                rate["t96"]["gain_"+metric]=a-b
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
                for key in ("first","arrived","exact","still"):
                    for prefix in ("original_","gain_"):
                        values.setdefault(prefix+key,"")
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

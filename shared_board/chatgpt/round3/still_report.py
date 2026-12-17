"""Regenerate the visible hand scores from the recorded Y8 trial counts."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from still_exam import OUT,CODE,TESTS,TAGS,SEED,B,T
from mep_exam import load
from canvas_report import write


def fraction(v):
    return float(100*np.mean(v)) if len(v) else None


def middle(v):
    return float(np.median(v)) if len(v) else None


def groups(view):
    out={}
    for key,cold in (("new",False),("cold",True)):
        records=[x for x in view["events"] if x["cold"]==cold]
        successes=[x for x in records if x["hit"] is not None and x["hit"]<=100]
        errors=[np.mean(r["stop"]) for r in successes if r["stop"]]
        assert len(successes)==len(errors)
        out.update({key:100*len(successes)/len(records) if records else None,
                    key+"_wins":len(successes),key+"_n":len(records),
                    key+"_first":fraction([q["first_crop"] is not None and q["first_crop"]<=99 for q in records]),
                    key+"_noticed":fraction([q["accepted"] is not None and q["accepted"]<=99 for q in records]),
                    key+"_ms":middle([20*q["hit"] for q in successes]),
                    key+"_error":middle(errors),
                    key+"_error_avg":float(np.mean(errors)) if len(errors) else None,
                    key+"_direct":float(np.mean([q["direct"] for q in successes])) if successes else None})
    stretches=view["rests"]
    out.update(quiet=fraction([moves==0 for duration,moves in stretches]),
               stopped=sum(int(moves==0) for duration,moves in stretches),stretches=len(stretches),
               moving_ticks=view["move"],idle_confirmations=view["accepted_idle"])
    return out


def limits(y,k):
    b=dict(cold=80) if k in ("shutter","faint") else dict(cold=80,new=90,quiet=90)
    fail=[name for name,v in b.items() if y[name] is None or y[name]<v]
    limits=("cold_error",) if k in ("shutter","faint") else ("new_error","cold_error")
    fail.extend(name for name in limits if y[name] is None or y[name]>=1.)
    return fail


def summary(f):
    data=np.array(f["single_ns"])*1.e-6
    assert data.shape==(384,2) and (data[:,1]>=data[:,0]).all() and data.min()>0
    return dict(parameters=1313,samples=384,net_p50=np.median(data[:,0]),
                net_p95=np.percentile(data[:,0],95),p50=np.median(data[:,1]),
                p95=np.percentile(data[:,1],95),within20=fraction(data[:,1]<=20))


def report():
    root=OUT/CODE
    rows=[]
    samples=[]
    lessons={}
    starting={}
    for tag in TAGS:
        s=int(tag[-1])
        fit=load(root/(tag+"_fit.json"))
        tested=load(root/(tag+"_test.json"))
        assert fit["tag"]==tested["tag"]==tag and fit["model"]==tested["model"]
        assert fit["parameters"]==1313 and fit["steps"]==1600 and fit["worlds"]==8192
        assert lessons.setdefault(s,fit["practice"])==fit["practice"]
        samples.append(dict(model=tag[0],seed=s,**summary(tested)))
        assert tested["panels"]==[tag+"_"+k+"_"+m+".json" for m,k in TESTS]
        for filename,(arm,k) in zip(tested["panels"],TESTS,strict=True):
            doc=load(root/filename)
            assert doc["tag"]==tag and doc["model"]==tested["model"]
            assert doc["arm"]==arm and doc["style"]==k and doc["n"]==B
            assert doc["begin"]==starting.setdefault(k,doc["begin"])
            short=k in ("shutter","faint")
            assert doc["ticks"]==len(doc["ns"])==(110 if short else T)
            assert doc["seed"]==(19673 if short else SEED)
            assert doc["state"]==12301 and doc["recovered"]
            for r in doc["events"]:
                assert r["cold"]==(r["start"]==0)
                assert r["hit"] is None or 1<=r["hit"]<=151
                assert not r["stop"] or r["hit"] is not None
            for duration,moves in doc["rests"]:
                assert 0<=moves<=duration
            measure=groups(doc)
            bad=limits(measure,k)
            rows.append(dict(model=tag[0]+arm,seed=s,style=k,**measure,bytes=doc["state"],
                         passed=int(not bad),failed="|".join(bad)))
        print(tag,"checked",flush=True)
    write(root/"per_panel.csv",rows)
    write(root/"latency.csv",samples)


if __name__=="__main__":
    report()

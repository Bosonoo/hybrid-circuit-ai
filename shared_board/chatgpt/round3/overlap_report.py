"""R3X. All final decisions from the stored per-world outcomes."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail_report import read,bootstrap,export,N,DRAWS,RESULTS

NAMES=("point","rejected","short","donor","erased","name","draw","ambiguity","replace","all","split")
FRACTIONS=("first_correct","first_alt","first_unrelated","last_correct","last_alt","last_unrelated")


def decode(bits):
    assert set(bits)==set(NAMES)
    assert all(len(v)==2*N and set(v)<={"0","1"} for v in bits.values())
    raw={k:np.array(list(bits[k]),float).reshape(2,N) for k in NAMES}
    assert (raw["point"]+raw["rejected"]<=1).all()
    total=np.minimum.reduce([raw[k] for k in ("point","name","draw","ambiguity","replace")])
    assert np.array_equal(total,raw["all"])
    marginal={k:v.mean(0) for k,v in raw.items()}
    joint={"pair_"+k:v.min(0) for k,v in raw.items()}
    return dict(**marginal,**joint,erase_loss=joint["pair_point"]-joint["pair_erased"],
                length_gain=joint["pair_point"]-joint["pair_short"])


def verdict(d,early,rate):
    marks=dict(point=90,pair_point=85,pair_name=85,pair_draw=85,ambiguity=90,replace=90)
    if early:
        marks.update(erase_loss=40,donor=85)
    if d==4:
        marks.update(length_gain=30)
    return [k for k,v in marks.items() if rate[k]<v]


def count(code="R3X",salts=(719483,218237),steps=4800,groups=2):
    path=RESULTS/code
    conditions=set(product(salts,(1,4),(0,32),(True,False),range(groups)))
    stamps={}
    sizes=[]
    practice={}
    rows=[]
    limits=[]
    stats={}
    diffs=[]
    for seed,fam in product(range(1,4),"CG"):
        tag=fam+"PE"+str(seed)
        fit=read(path/(tag+"_fit.json"))
        test=read(path/(tag+"_test.json"))
        assert tag==fit["tag"]==test["tag"] and test["worlds"]==N
        assert test["checksum"]==fit["model"]!=fit["initial"]
        assert fit["seed"]==seed and fit["updates"]==steps and fit["batch"]==32
        assert fit["check"]["replay"]<=.002 and fit["check"]["drift"]<.0001
        assert fit["curve"][-1]["at"]==steps and sum(y["updates"] for y in fit["curve"])==steps
        assert sum(y["total"] for y in fit["curve"])==32*steps
        key=tuple(fit[k] for k in ("practice","first","last"))
        assert practice.setdefault(seed,key)==key
        sizes.append(fit["parameters"])
        seen=set()
        for p in test["panels"]:
            case=tuple(p[k] for k in ("salt","depth","gap","early","fresh"))
            assert case in conditions and case not in seen
            assert stamps.setdefault(case,p["test"])==p["test"]
            seen.add(case)
            salt,d,wait,early,fresh=case
            data=decode(p["bits"])
            stats[fam,seed,*case]=data
            assert 0<=p["drift"]<.0001
            assert len(p["mean"])==6 and min(p["mean"])>=0 and max(p["mean"])<=1.0001
            gen=np.random.default_rng([740523,salt,d])
            w=gen.multinomial(N,np.full(N,1/N),size=DRAWS).astype(float)
            rate,ci=bootstrap(data,w)
            fail=verdict(d,early,rate)
            meta=dict(tag=tag,family=fam,seed=seed,salt=salt,depth=d,gap=wait,early=int(early),fresh=fresh)
            rows.append(dict(**meta,passed=int(not fail),failed="|".join(fail),**rate,
                             **dict(zip(FRACTIONS,p["mean"],strict=True)),drift=p["drift"]))
            limits.append(dict(**meta,intervals=ci))
        assert seen==conditions
    assert max(sizes)<1.01*min(sizes)
    assert len(set(practice.values()))==3 and len(set(stamps.values()))==len(conditions)
    for z,data in stats.items():
        fam,seed,salt,d,wait,early,fresh=z
        comparisons={}
        if fam=="C":
            comparisons["c_minus_g"]=stats["G",*z[1:]]
        if fresh:
            comparisons["new_minus_old"]=stats[*z[:-1],0]
        if wait:
            comparisons["long_minus_short"]=stats[*z[:4],0,early,fresh]
        gen=np.random.default_rng([740523,salt,d])
        w=gen.multinomial(N,np.full(N,1/N),size=DRAWS).astype(float)
        for name,y in comparisons.items():
            delta={k:data[k]-y[k] for k in ("point","pair_point","pair_name","pair_draw",
                                            "ambiguity","replace","donor","pair_all")}
            rate,ci=bootstrap(delta,w)
            for k,v in rate.items():
                diffs.append(dict(family=fam,seed=seed,salt=salt,depth=d,gap=wait,early=int(early),
                                  fresh=fresh,contrast=name,metric=k,points=v,low=ci[k][0],high=ci[k][1]))
    return rows,limits,diffs


def report(code="R3X",salts=(719483,218237),steps=4800,groups=2):
    folder=RESULTS/code
    rows,panels,diff=count(code,salts,steps,groups)
    export(folder/"per_panel.csv",rows)
    export(folder/"differences.csv",diff)
    (folder/"intervals.json").write_text(json.dumps(dict(draws=DRAWS,worlds=N,panels=panels),
                      sort_keys=True,separators=(",",":")),encoding="utf8",newline="\n")
    for fam,fresh in product("CG",range(groups)):
        subset=[x for x in rows if x["family"]==fam and x["fresh"]==fresh]
        print(fam,fresh,sum(x["passed"] for x in subset),"/",len(subset),min(x["pair_point"] for x in subset))


if __name__=="__main__":
    argparse.ArgumentParser().parse_args()
    report()

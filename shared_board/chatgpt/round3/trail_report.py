"""Paired scoring for the R3T relation trial. No checkpoint access."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

RESULTS=Path(__file__).resolve().parent/"results"
TIMES=(0,1,2,4,8)
OTHER=("pulse","links","equal","stale","spell","draw","direct","reject","complete")
INPUT=tuple("p"+str(t) for t in TIMES)+OTHER
N=128
DRAWS=2000


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def scores(bits,d):
    assert set(bits)==set(INPUT)
    assert all(len(s)==2*N and set(s)<={"0","1"} for s in bits.values())
    a={k:(np.frombuffer(bits[k].encode("ascii"),"u1")==49).reshape(2,N) for k in INPUT}
    assert np.array_equal(a["equal"],a["p1"])
    assert not np.any(a["stale"]&a["p8"])
    assert np.array_equal(a["complete"],np.logical_and.reduce(
                            [a[k] for k in ("p8","draw","spell","direct","reject")]))
    # Preserve the twins as a pair even for marginal estimates. Convert
    # to signed floats before differences so a harm counts against gains.
    indiv={k:x.mean(0) for k,x in a.items()}
    pairs={"both"+k.removeprefix("p") if k in ["p"+str(t) for t in TIMES]
           else "both"+k:x.all(0).astype(float) for k,x in a.items()}
    gain={"gain_half":pairs["both8"]-pairs["both"+str(d//2)],
          "gain_equal":pairs["both8"]-pairs["bothequal"]}
    return dict(**indiv,**pairs,**gain)


def failures(rate,d):
    rule={"p8":90,"both8":85,"bothspell":85,"bothdraw":85,"reject":90,
          "direct":90,"pulse":85,"links":85}
    if d>=4:
        rule.update(gain_half=30,gain_equal=30)
    return [k for k,x in rule.items() if rate[k]<x]


def bootstrap(out,counts):
    x=np.stack(list(out.values()),1)
    values=x.mean(0)*100
    # The resampling unit is one complete display with both alternatives.
    q=np.quantile((counts@x)*(100/N),[.025,.975],axis=0)
    return ({k:float(z) for k,z in zip(out,values,strict=True)},
            {k:[float(v) for v in col] for k,col in zip(out,q.T,strict=True)})


def export(path,rows):
    with path.open("w",newline="",encoding="utf8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def assemble(code="R3T",salts=(134111,883213),suffix="PE",updates=2400,folder=None,extra=()):
    folder=RESULTS/code if folder is None else folder
    cases=list(product(salts,(1,2,4,8),(False,True),(False,True)))
    cases.extend(extra)
    markers={}
    practice={}
    sizes=[]
    rows=[]
    limits=[]
    series={}
    contrasts=[]
    drift=0.
    for seed,family in product((1,2,3),"CG"):
        tag=family+suffix+str(seed)
        fit=read(folder/(tag+"_fit.json"))
        test=read(folder/(tag+"_test.json"))
        assert fit["tag"]==test["tag"]==tag
        assert fit["seed"]==seed and fit["batch"]==32 and fit["updates"]==updates
        assert test["worlds"]==N and len(test["panels"])==len(cases)
        assert fit["model"]==test["checksum"]!=fit["initial"]
        assert sum(z["updates"] for z in fit["curve"])==updates
        assert sum(z["total"] for z in fit["curve"])==updates*fit["batch"]
        assert fit["curve"][-1]["at"]==updates
        lesson=tuple(fit[k] for k in ("practice","first","last"))
        assert practice.setdefault(seed,lesson)==lesson
        sizes.append(fit["parameters"])
        seen=set()
        for panel in test["panels"]:
            key=tuple(panel[k] for k in ("salt","depth","fresh","echo"))
            assert key in cases and key not in seen
            seen.add(key)
            salt,d,f,e=key
            assert markers.setdefault(key,panel["test"])==panel["test"]
            assert 0<=panel["mass"]<=.0001
            drift=max(panel["mass"],drift)
            obs=scores(panel["bits"],d)
            series[family,seed,*key]=obs
            r=np.random.default_rng([40551,salt,d])
            count=r.multinomial(N,np.full(N,1/N),size=DRAWS).astype(float)
            rate,ci=bootstrap(obs,count)
            bad=failures(rate,d)
            meta=dict(tag=tag,family=family,seed=seed,salt=salt,depth=d,
                      fresh=int(f),echo=int(e))
            rows.append(dict(**meta,passed=int(not bad),failed="|".join(bad),**rate))
            limits.append(dict(**meta,bounds=ci))
        assert set(cases)==seen
    assert len(set(practice.values()))==3
    assert len(set(markers.values()))==len(cases)
    assert max(sizes)<=min(sizes)*1.01
    for k in sorted(series):
        fam,seed,salt,d,f,e=k
        r=np.random.default_rng([40551,salt,d])
        weight=r.multinomial(N,np.full(N,1/N),size=DRAWS).astype(float)
        # These additional contrasts are descriptive. They do not
        # replace the absolute scores in each cell as decision rules.
        comparison={}
        if fam=="C":
            comparison["c_minus_g"]=series["G",*k[1:]]
        if e:
            comparison["echo_minus_once"]=series[*k[:-1],False]
        if f==1:
            comparison["new_minus_known"]=series[*k[:-2],False,e]
        for pair,target in comparison.items():
            diff={z:series[k][z]-target[z] for z in
                  ("p8","both8","bothspell","bothdraw","stale","reject","direct","bothcomplete")}
            avg,ci=bootstrap(diff,weight)
            for z,rate in avg.items():
                contrasts.append(dict(family=fam,seed=seed,salt=salt,depth=d,fresh=int(f),
                     echo=int(e),contrast=pair,metric=z,points=rate,low=ci[z][0],high=ci[z][1]))
    return rows,dict(worlds=N,draws=DRAWS,max_mass_error=drift,panels=limits),contrasts


def report(**kwargs):
    folder=RESULTS/kwargs.get("code","R3T")
    rows,payload,contrast=assemble(**kwargs)
    export(folder/"per_panel.csv",rows)
    export(folder/"contrasts.csv",contrast)
    (folder/"intervals.json").write_text(json.dumps(payload,sort_keys=True,separators=(",",":")),
                                         encoding="utf8",newline="\n")
    print(len(rows),"cells",sum(z["passed"] for z in rows),"passed",payload["max_mass_error"])
    for family,fresh,echo in product("CG",(0,1),(0,1)):
        group=[z for z in rows if (z["family"],z["fresh"],z["echo"])==(family,fresh,echo)]
        print(family,fresh,echo,sum(z["passed"] for z in group),"/",len(group),
              "worst paired",min(z["both8"] for z in group))


if __name__=="__main__":
    argparse.ArgumentParser().parse_args()
    report()

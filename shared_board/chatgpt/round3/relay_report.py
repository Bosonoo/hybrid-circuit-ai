"""R3DCR. Same marks, plus direct controls and a range measurement."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from steady_world import STATIC,ARCHIVE,HOLD,TIMES,KINDS,N,collection
from steady_fit import TICKS,UD,BATCH,TRAIN,LIMIT,LENGTH,OUT,CODE as PARENT,TAGS,course
from flood_report import read,write,score,pairs
from relay_cell import CODE,VARIANTS,SOURCE,WIRE
from relay_world import SALTS,track


def grades(kind,when):
    if when not in ("t96","t256"):
        return {},{}
    if kind in ("sealed","empty","dark"):
        return dict(still=95),{}
    good=dict(arrived=85,exact=80,first=90)
    if kind in ("duel","lost","fork"):
        good.update(pair_first=85,pair_exact=75)
    if kind=="duel" and when=="t256":
        good.update(gain16=50,gain_cut=50)
    return good,dict(crash=5)


def rates(case,kind,tag,trial):
    assert trial["proof"]==case.proof()
    rec=trial["policy"]
    present={"t"+str(t) for t in (HOLD if kind in STATIC else TIMES)}
    if kind=="duel":
        present.update(("cut","A" if tag[1]=="S" else "S"))
    assert set(rec)==present
    policy={m:score(case,r["actions"]) for m,r in rec.items()}
    result={}
    for t,v in policy.items():
        part={k:v[k] for k in ("first","exact","arrived","still","crash")}
        if kind in ("sealed","fork",*ARCHIVE):
            part={k:z.reshape(2,-1).mean(0) for k,z in part.items()}
            part.update(pair_first=pairs(v["first"]),pair_exact=pairs(v["exact"]))
        if kind=="duel" and t=="t256":
            for e in ("t16","cut"):
                part["gain"+("16" if e=="t16" else "_cut")]=part["pair_exact"]-pairs(
                       policy[e]["exact"])
        result[t]=part
    return result


def report():
    torch.set_num_threads(1)
    base=OUT/CODE
    cases={s:collection(s) for s in SALTS}
    stats={}
    rows,intervals,delta=[],[],[]
    distances=[]
    components=[]
    tracks={s:track(s) for s in SALTS}
    for tag in TAGS:
        fit=read(OUT/PARENT/(tag+"_fit.json"))
        doc=read(base/(tag+"_test.json"))
        assert fit["tag"]==doc["tag"]==tag and fit["seed"]==int(tag[-1])
        assert fit["initial"]!=fit["model"]==doc["model"]
        assert (fit["steps"],fit["batch"],fit["examples"])==(UD,BATCH,TRAIN)
        assert (fit["max_target"],fit["ticks"],fit["extent"])==(LIMIT,TICKS,LENGTH)
        assert sum(x["n"] for x in fit["curve"])==UD
        stats[tag]=fit
    for seed in "123":
        active=[r for tag,r in stats.items() if tag[-1]==seed]
        assert {r["practice"] for r in active}=={course(int(seed),"cpu")[-1]}
        for f in "CG":
            assert stats[f+"S"+seed]["initial"]==stats[f+"A"+seed]["initial"]
        p=[r["parameters"] for r in active]
        assert max(p)<1.01*min(p)
    final={}
    for tag in TAGS:
        doc=read(base/(tag+"_test.json"))
        assert len(doc["trials"])==(len(KINDS)+1)*len(SALTS)
        bad=0
        for s in SALTS:
            distance=doc["trials"][f"{s}_track"]
            assert distance["proof"]==tracks[s].proof()
            d=score(tracks[s],distance["policy"]["t256"]["actions"])
            for length in np.unique(d["distance"]):
                chosen=d["distance"]==length
                assert chosen.sum()==2
                level=SOURCE*WIRE**(int(length)-1)
                mark=dict(model=tag[:2],seed=tag[-1],salt=s,length=int(length),n=2,
                          threshold=doc["threshold"],ideal=level,
                          predicted=int(level>doc["threshold"]))
                distances.append(dict(**mark,**{a:int(d[a][chosen].sum()) for a in (
                                      "first","exact","still","crash")}))
            for k in KINDS:
                v=doc["trials"][f"{s}_{k}"]
                scores=rates(cases[s][k],k,tag,v)
                final[tag,s,k]=scores["t256"]
                if k in ("duel","far"):
                    assert set(v["extras"])==set(VARIANTS)
                    for name,ctrl in {**v["extras"],"both":v["policy"]["t256"]}.items():
                        d=score(cases[s][k],ctrl["actions"])
                        q=pairs(d["exact"]) if k=="duel" else d["exact"]
                        components.append(dict(model=tag[:2],seed=tag[-1],salt=s,style=k,
                            law=name,exact=q.mean()*100,arrived=d["arrived"].mean()*100,
                            still=d["still"].mean()*100,first=d["first"].mean()*100))
                for t,vals in scores.items():
                    z=v["policy"][t]
                    assert 0<=z["peak"]<=1 and 0<=z["change"]<=1
                    mark=dict(model=tag[:2],seed=int(tag[-1]),salt=s,style=k,when=t)
                    row=dict(**mark,pair_first="",pair_exact="",gain16="",gain_cut="")
                    total=len(vals["first"])
                    g=np.random.default_rng(717871+s)
                    draws=g.multinomial(total,np.full(total,1./total),size=2000)
                    for a,b in vals.items():
                        assert len(b)==total
                        row[a]=b.mean()*100
                        u,w=np.percentile(100*(draws @ b)/total,(2.5,97.5))
                        intervals.append(dict(**mark,measure=a,rate=row[a],low=u,high=w))
                    floor,cap=grades(k,t)
                    failed=[a for a,b in floor.items() if row[a]<b]+[a for a,b in cap.items() if row[a]>b]
                    if t=="t256" and z["change"]>1.e-5:
                        failed.append("residual")
                    bad+=int(bool(failed))
                    row.update(residual=z["change"],peak=z["peak"],required=int(bool(floor)),
                               passed=int(not failed),failed="|".join(failed))
                    rows.append(row)
        print(tag,bad,"missed panels",flush=True)
    for tag in TAGS:
        if tag[1]!="S":
            continue
        for s in SALTS:
            for k in KINDS:
                for m,a in final[tag,s,k].items():
                    if m.startswith("gain"):
                        continue
                    b=final[tag[0]+"A"+tag[2],s,k][m]
                    n=len(a)
                    draws=np.random.default_rng(s+717871).multinomial(n,np.full(n,1./n),2000)
                    lo,hi=np.percentile(100*(draws @ (a-b))/n,(2.5,97.5))
                    delta.append(dict(model=tag[0],seed=tag[-1],salt=s,style=k,key=m,
                      strongest=100*a.mean(),mean=100*b.mean(),gain=100*(a-b).mean(),low=lo,high=hi))
    write(base/"per_panel.csv",rows)
    write(base/"intervals.csv",intervals)
    write(base/"differences.csv",delta)
    write(base/"range.csv",distances)
    write(base/"controls.csv",components)


if __name__=="__main__":
    report()

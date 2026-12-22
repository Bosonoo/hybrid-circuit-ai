"""BYHEARTR. Same decision and learned coefficients, revised single-word release."""
import csv
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import report
import byheart_measure as m
import byheart_cell as cell
import marginaliar_release as revision
from byheart_scores import old,read,digest,H,signature,FRESH,PARENTS
from autograph_cases import origin,kind,rows,is_exact


def data(k):
    for p in sorted((report.HERE/"metrics").glob("byheart_"+k+"_*.csv")):
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def change(x,y,only):
    # Look at the decision first. No confidence or threshold re-tuning.
    assert all(x[q]==y[q] for q in ("j","event","draw","panel","valid","distinct",
               "method","direct","look","signal","switched"))
    if not x["look"]:
        assert x["response"]==y["response"]
    return dict(method=x["method"],panel=x["panel"],j=x["j"],draw=x["draw"],
            event=x["event"],look=x["look"],unassisted=x["direct"],
            before=x["correct"],after=y["correct"],new=y["response"],
            prior_harm=x["spoiled"],recovered=x["spoiled"]*y["correct"],
            just=x["spoiled"]*only,just_fixed=x["spoiled"]*only*y["correct"],
            new_loss=y["spoiled"]*x["correct"],strict=y["strict"],
            stale=y["new_stale"],imagined=y["new_imagined"],net=y["correct"]-x["correct"])


def pair(t,a,i,frozen,master,wires):
    p=revision.folder(H,a,i)
    q=old.folder(H,a,i)
    cfg=revision.settings(H,a,i)
    assert cfg==read(p/"settings.json")
    weights=read(q/"fit.json")["weights"]
    result,_,items=revision.verified(H,a,i,cfg,weights,read)
    assert result==read(p/"result.json") and revision.replay(p)==read(p/"restart.json")
    tag=dict(arm=a,seed=i)
    active=master[a,i]
    assert active["prior"]==cfg["former"]
    before,after,alone=[],[],{}
    for v in FRESH:
        s=read(old.prior(H,a,i)/(v+".private"))
        earlier=read(q/(v+".private"))
        later=read(p/(v+".private"))
        records=old.collect(q,H,a,i,v,read(q/(v+".json")))
        before.extend(m.details(v,s,earlier,records,wires))
        after.extend(m.details(v,s,later,[r for r in items if r["panel"]==v],wires))
        for d in ("0","1"):
            for event in m.EVENTS:
                for mode in ("direct","blank"):
                    assert earlier[d][event][mode]==later[d][event][mode]
            for j,r in enumerate(rows(v)):
                name=origin(kind(v),r,s[d]["opening"][j])
                for event in m.EVENTS:
                    alone[v,int(d),j,event]=is_exact(name,earlier[d][event]["own"][j])
    assert len(before)==len(after)==336
    assert all(np.array_equal(u,v) for u,v in zip(m.inputs(before),m.inputs(after),strict=True))
    w={k:np.array([v for j,v in sorted(frozen[a,i,k].items())]) for k in cell.FITS}
    assert signature({k:v.tolist() for k,v in w.items()})==active["coefficients"]
    first=m.result(before,w)
    assert signature(first["choices"])==active["outcomes"]
    last=m.result(after,w)
    changes=[]
    for u,v in zip(first["choices"],last["choices"],strict=True):
        changes.append(change(u,v,alone[u["panel"],u["draw"],u["j"],u["event"]]))
    t["paired"].extend(dict(**tag,**z) for z in changes)
    for k,groups in last["totals"].items():
        for group,r in groups.items():
            assert r["look"]==first["totals"][k][group]["look"]
            t["events"].append(dict(**tag,method=k,group=group,**r))
        for group in ("primary","continuations","all"):
            events=m.PRIMARY if group=="primary" else ("continue","natural") if group=="continuations" else m.EVENTS
            selection=[r for r in changes if r["method"]==k and r["event"] in events]
            sums={j:sum(x[j] for x in selection) for j in selection[0] if type(selection[0][j])==int and j not in ("draw","j")}
            assert sums["after"]-sums["before"]==sums["net"]
            t["summary"].append(dict(**tag,method=k,group=group,n=len(selection),**sums))
    t["decisions"].append(dict(**tag,**last["decision"],
           **{"rank_"+k:v for k,v in last["concordance"].items()},parent=active["outcomes"],
           source=digest(p/"result.json"),replay=digest(p/"restart.json"),release=cfg["release"],
           weights=active["coefficients"],action=signature(last["choices"]),
           reports=signature(changes)))


def emit():
    t=defaultdict(list)
    frozen=defaultdict(dict)
    for r in data("learned"):
        frozen[r["arm"],int(r["seed"]),r["method"]][int(r["idx"])]=float(r["weight"])
    master={(r["arm"],int(r["seed"])):r for r in data("actors")}
    wires=cell.tables()
    for i in (1,2,3):
        for a in PARENTS:
            pair(t,a,i,frozen,master,wires)
    assert len(t["decisions"])==9 and len(t["paired"])==9*336*7
    checks={}
    for key,part in t.items():
        for j in range(0,len(part),1700):
            name="byheartr_"+key+"_%02d.csv"%(1+j//1700)
            report.output(name,part[j:j+1700])
            checks[name]=digest(report.HERE/"metrics"/name)
    print("BYHEARTR",len(checks),signature(checks))


if __name__=="__main__":
    emit()

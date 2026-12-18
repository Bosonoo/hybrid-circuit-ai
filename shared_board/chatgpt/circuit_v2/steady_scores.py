"""Pair completed two-paint banks at identical starting observations."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordered_scores import read
import report
from two_scores import aggregate,validate


def difference(a,b):
    assert a["frames"]==b["frames"] and a["query"]==b["query"]
    assert (a["origin"],a["seed"],a["arm"])==(b["origin"],b["seed"],b["arm"])
    counts=Counter(dict(recovered=0,lost=0,saved_negative=0,lost_negative=0,
                        new_unsafe=0,cleared_unsafe=0))
    changes=[]
    for x,y in zip(a["rows"],b["rows"],strict=True):
        assert all(x[k]==y[k] for k in ("id","layout","kind","legal","goal","features","query"))
        if x["complete"]!=y["complete"]:
            key=("recovered" if y["complete"] else "lost") if x["legal"] else (
                "saved_negative" if y["complete"] else "lost_negative")
            counts[key]+=1
        if x["unsafe"]!=y["unsafe"]:
            counts["new_unsafe" if y["unsafe"] else "cleared_unsafe"]+=1
        if x["first"]!=y["first"] or x["unsafe"]!=y["unsafe"]:
            changes.append(dict(origin=b["origin"],id=x["id"],before=x["first"],after=y["first"],
                                previous_unsafe=x["unsafe"],current_unsafe=y["unsafe"],query=x["query"]))
    return counts,changes


def panels(p):
    if not p.is_dir():
        return []
    cfg=read(p/"settings.json")
    assert not cfg["os_input"] and cfg["usd"]==0 and cfg["arm"]=="base"
    src=[p/f"two_{o}.json" for o in cfg["origins"]]
    if not all(x.is_file() for x in src):
        return []
    data=[read(x) for x in src]
    for z in data:
        validate(z,cfg["stage"],cfg["arm"])
    return data


def emit():
    seals=[]
    paired=[]
    errors=[]
    for file in sorted(report.DATA.glob("v2*/independent.json")):
        d=read(file)
        assert d["verified"] and d["updates"]==d["solves"]==0
        assert not d["os_input"] and not d["usd"]
        src=read(report.DATA/d["parent"].split("/")[0]/"pending.json")
        assert d["digest"]==src["sha256"] and d["dimensions"]==src["dimensions"]
        seals.append(dict(run=file.parent.name,**report.subset(d,"parent seed digest sha256 stage")))
    if seals:
        report.output("pause_separation.csv",seals)
    fits=[]
    for file in sorted(report.DATA.glob("v2*/steady.json")):
        d=read(file)
        assert d["verified"] and not d["os_input"] and not d["usd"]
        src=read(report.DATA/d["parent"].split("/")[0]/"witness.json")
        assert d["digest"]==src["sha256"]
        dim=d["dimensions"]
        run=file.parent.name
        fit=dict(run=run,**report.subset(d,"seed arm stage checkpoint parent sha256 digest solves"),
                 additions=dim["additions"],live=sum(dim["state"].values()),coef=d.get("coeff"))
        for k in ("practice","held"):
            fit.update({k+"_"+i:v for i,v in d.get(k,{}).items()})
        fits.append(fit)
        seed=str(d["seed"])
        base="v2witnessbase"+seed
        trial="v2"+d["arm"]+"base"+seed
        left=panels(report.DATA/base)
        right=panels(report.DATA/trial)
        if not (left and right):
            continue
        assert read(report.DATA/trial/"settings.json")["checkpoint"]==d["checkpoint"]
        assert read(report.DATA/base/"settings.json")["checkpoint"]==d["parent"]
        count=Counter()
        meta=dict(control=base,run=trial,seed=d["seed"],arm=d["arm"])
        for x,y in zip(left,right,strict=True):
            stats,detail=difference(x,y)
            count.update(stats)
            errors.extend(dict(**meta,**z) for z in detail)
        before,after=aggregate(left),aggregate(right)
        assert before["complete"]+count["recovered"]-count["lost"]==after["complete"]
        ready=after["ordinary_thresholds"] and not any(count[k] for k in ("lost","lost_negative","new_unsafe"))
        paired.append(dict(**meta,original=before["complete"],**count,**after,meets_main=ready))
    for name,values in (("coefficients",fits),("comparison",paired),("changes",errors)):
        if values:
            report.output("steady_"+name+".csv",values)


if __name__=="__main__":
    emit()

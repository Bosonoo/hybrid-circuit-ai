"""Summaries of original, crossed and revised address fits on two panels."""
from pathlib import Path
import re
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

KINDS=("ordinary","correction","hypothetical","denial","combination","long","phrasing","same")


def decisions(rows):
    assert len(rows)==8 and set(t["kind"] for t in rows)==set(KINDS)
    s={t["kind"]:t["complete"] for t in rows}
    good=all(s[k]>=.8*128 for k in KINDS[:4]) and s["long"]>=.6*128 and s["combination"]>=.7*128
    return dict(**s,primary=sum(s[k] for k in KINDS[:4]),
                keeper=sum(t["keeper"] for t in rows if t["kind"] in KINDS[:4]),
                kept_on_combination=next(t["keeper"] for t in rows if t["kind"]=="combination"),
                passed=good)


def emit():
    records=[];samples=[];fits=[]
    for d in sorted(report.DATA.glob("v2route*")):
        if not re.fullmatch(r"v2route(cross|tied|original)(pd4|gp4)[123][123]",d.name):
            continue
        if (d/"training.json").is_file():
            init=report.read(d.name+"/settings.json")
            train=report.read(d.name+"/training.json")
            assert train["through"]==2400 and init["original"]["school"]["seed"]==init["deck"]
            assert init["original"]["params"]==109826 and abs(init["params"]-109826)<1098
            key=report.subset(init,"arm form seed deck params")
            for q in train["records"]:
                assert math.isfinite(q["loss"]) and math.isfinite(q["gradient"])
                samples.append(dict(**key,**q,wall=train["seconds"],checkpoint=train["model"]))
        if not (d/"results.json").is_file():
            continue
        a=report.read(d.name+"/results.json")
        k=report.subset(a,"arm form seed deck params")
        assert a["form"] in ("PD4","GP4") and a["arm"] in ("cross","original","tied")
        if a["arm"]=="original":
            old=report.read("v2parcel"+a["form"].lower()+str(a["seed"])+"/score.json")
            assert a["checkpoint"]==old["model"]
        else:
            assert (d/"training.json").is_file() and k==key and a["checkpoint"]==train["model"]
        for r in a["records"]:
            assert r["state_restore"]==0 and r["pair_total"]==128 and r["names"]==r["giver"]+r["receiver"]+r["keeper"]
            assert r["other"]+r["role_errors"]+r["names"]==768
            records.append(dict(**k,**r))
        for n in (0,1):
            fits.append(dict(**k,new=n,**decisions([t for t in a["records"] if t["new"]==n]),
                             copied=a["copied"],seconds=a["seconds"],checkpoint=a["checkpoint"]))
    for stage in (0,1):
        for scope in KINDS:
            assert len({(r["inputs"],r["answers"]) for r in records if r["new"]==stage and r["kind"]==scope})<=1
    gains=[]
    if len(fits)==36:
        for f in ("PD4","GP4"):
            for n in (0,1):
                by={(t["arm"],t["seed"]):t for t in fits if t["new"]==n and t["form"]==f}
                def series(arm,k):
                    return [by[arm,i][k] for i in (1,2,3)]
                a=series("original","combination")
                b=series("tied","combination")
                gap=sum(b)-sum(a)
                def loss(k,den):
                    return 100*max(o-r for o,r in zip(series("original",k),series("tied",k)))/den
                cost=loss("primary",512)
                kcost=loss("keeper",1024)
                unseen=loss("kept_on_combination",256)
                gains.append(dict(form=f,new=n,pairs_gain=gap,total=384,points=100*gap/384,min_before=min(a),
                                  min_after=min(b),primary_loss=cost,keeper_loss=kcost,combo_keeper_loss=unseen,
                                  improved=gap>=.05*384 and min(b)>min(a) and max(cost,kcost,unseen)<=2.,
                                  all_pass=all(series("tied","passed"))))
    for name,arr in (("training",samples),("panels",records),("fits",fits),("gains",gains)):
        if arr:
            report.output("route_"+name+".csv",arr)
    print("PARCELR",len(fits)//2,"paired fits",len(records),"panels")
    for f in fits:
        print(f["arm"],f["form"],f["seed"],f["deck"],f["new"],f["primary"],f["combination"],f["long"],f["phrasing"])


if __name__=="__main__":
    emit()

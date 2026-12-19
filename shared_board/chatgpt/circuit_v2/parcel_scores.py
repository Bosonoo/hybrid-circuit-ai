"""Aggregate strictly paired scores, interventions, price-free smoke and run checks."""
from pathlib import Path
import math
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report


MAIN=("ordinary","correction","hypothetical","denial")
ORDERS=tuple("".join(p) for p in itertools.product("FP","RD","14"))
FORMS=ORDERS+("GP4","GRU")


def facts(z,count):
    mask=z["valid"]
    assert len(mask)==count and z["pair_total"]==count and all(len(q)==6 for q in mask)
    assert set(sum(mask,[]))<={0,1}
    assert z["names"]==sum(map(sum,mask))
    assert z["name_total"]==count*6
    assert z["opposite"]<=z["role_errors"] and z["role_errors"]+z["names"]+z["other"]==6*count
    assert z["complete"]==sum(map(all,mask))
    assert z["histories"]==sum(all(row[i:i+3]) for row in mask for i in (0,3))
    assert z["directional"]==sum(all(q[i] for i in (0,1,3,4)) for q in mask)
    assert z["unchanged"]==sum(q[2]*q[5] for q in mask)
    for k,r in enumerate(("giver","receiver","keeper")):
        assert z[r]==sum(q[k]+q[k+3] for q in mask)
    return report.subset(z,"complete pair_total histories names name_total chars giver receiver keeper opposite "
                         "role_errors other unchanged directional prediction")


def summarize(score,settings):
    panels=score["panels"]
    form,seed=score["form"],score["seed"]
    assert form in FORMS and seed in (1,2,3) and form==settings["form"] and seed==settings["seed"]
    assert len(panels)==9
    assert score["denominator"]==256 and 0<=score["copied"]<=256
    rows=[];controls=[];checks=[]
    marks={}
    for z in panels:
        k=z["kind"]
        proof=z["proof"]
        assert proof["max_restart"]==proof["response_changes"]==proof["silent_drift"]==0
        assert proof["commits"]==(0 if form=="GRU" else proof["events"])
        assert math.isfinite(z["max_bank"]) and math.isfinite(z["max_voltage"])
        key=dict(form=form,seed=seed,kind=k)
        checks.append(dict(**key,**proof,bank=z["max_bank"],voltage=z["max_voltage"],
                           input_digest=z["scene"],target_digest=z["label"]))
        m=facts(z["clean"],128)
        marks[k]=m["complete"]
        rows.append(dict(**key,**m))
        for c,u in z["controls"].items():
            controls.append(dict(**key,change=c,**facts(u,128)))
    assert set(marks)==set(MAIN+("combination","phrasing","same","fixed","long"))
    summary=dict(form=form,seed=seed,**marks,copy=score["copied"],copy_total=256,
                 primary=sum(marks[k] for k in MAIN),primary_total=512,
                 passed=all(marks[k]>=.8*128 for k in MAIN) and marks["long"]>=.6*128 and marks["combination"]>=.7*128,
                 eval_seconds=score["seconds"],checkpoint=score["model"])
    return summary,rows,controls,checks


def effects(rows):
    table={(x["form"],x["seed"],x["kind"]):x for x in rows}
    splits=[]
    for j,dim in enumerate(("product","residual","later")):
        for a in ORDERS:
            key=("P","D","4")[j]
            if a[j]==key:
                continue
            b=a[:j]+key+a[j+1:]
            for s in (1,2,3):
                if not all((f,s,k) in table for f in (a,b) for k in MAIN):
                    continue
                def gap(metric):
                    return sum(table[b,s,k][metric]-table[a,s,k][metric] for k in MAIN)
                splits.append(dict(factor=dim,first=a,second=b,seed=s,complete_gain=gap("complete"),
                                   pairs=512,points=100*gap("complete")/512,keeper_gain=gap("keeper"),
                                   keepers=1024,keeper_points=100*gap("keeper")/1024,
                                   keep_both_gain=gap("unchanged")))
    return splits


def emit():
    tables={key:[] for key in ("training","fits","scores","controls","checks","lessons","pilot")}
    for seed in (1,2,3):
        record="v2parcelschool"+str(seed)+"/cases.json"
        if not (report.DATA/record).is_file():
            continue
        school=report.read(record)
        for stage in school["stages"]:
            tables["lessons"].append(dict(seed=seed,**stage,code=school["code"]))
        for form in FORMS:
            for pilot in (True,False):
                stem=("v2parcelcheck" if pilot else "v2parcel")+form.lower()+str(seed)+"/"
                f=stem+"training.json"
                if not (report.DATA/f).is_file():
                    continue
                t=report.read(f)
                q=report.read(stem+"settings.json")
                assert t["settings"]==q and q["school"]==school and q["form"]==form and q["seed"]==seed
                assert t["updates"]==q["steps"]==(36 if pilot else 2400)
                assert q["batch"]==64 and q["clip"]==1 and q["rate"]==.0025
                cfg=report.subset(q,"form seed params width bank rate batch optimizer clip steps device graph guard")
                for r in t["records"]:
                    assert math.isfinite(r["loss"]) and math.isfinite(r["gradient"])
                    tables["pilot" if pilot else "training"].append(dict(**cfg,**r,wall=t["elapsed"],
                        optimization_seconds=t["optimization_seconds"],resume=t["resume"],cell=q["code"]["parcel_cell.py"],
                        train=q["code"]["parcel_train.py"]))
                if pilot or not (report.DATA/stem/"score.json").is_file():
                    continue
                s,rows,controls,checks=summarize(report.read(stem+"score.json"),q)
                tables["fits"].append(s)
                tables["scores"].extend(rows)
                tables["controls"].extend(controls)
                tables["checks"].extend(checks)
                print(form,seed,s["primary"],s["combination"],s["long"],s["phrasing"],s["passed"])
    for k in {row["kind"] for row in tables["checks"]}:
        assert len({(r["input_digest"],r["target_digest"]) for r in tables["checks"] if r["kind"]==k})==1
    tables["effects"]=effects(tables["scores"])
    for k,v in tables.items():
        if v:
            report.output("parcel_"+k+".csv",v)


if __name__=="__main__":
    emit()

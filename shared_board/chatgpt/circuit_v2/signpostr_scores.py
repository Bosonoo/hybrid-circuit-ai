"""SIGNPOSTR. Regrade each closed-loop comparison and verify matched exposure."""
from pathlib import Path
from collections import defaultdict
import sys
import math
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from signpost_train import (LR,WD,BETAS,BATCH,SIZE,STEPS,SALT,GAIN,LOCK,
               digest,KINDS,signature,directory as parent)
from signpost_grade import compare,MINIMUM
from signpostr_train import files,directory,SEAL,both_decks
from signpostr_run import paths,metadata,TRIALS,SPLITS,ARMS,check,result

R=report.DATA


def check_fit(path,i,mode,t):
    meta=dict(seed=i,kind=mode)
    opts=report.read(path/"settings.json")
    assert opts["kind"]==mode and opts["seed"]==i and opts["code"]==files()
    assert opts["holdout"]==LOCK and opts["count"]==8608 and opts["state"]==66
    assert opts["width"]==SIZE and opts["gain"]==GAIN and opts["course"]==SALT
    assert (opts["steps"],opts["batch"],opts["lr"],opts["wd"],opts["betas"])==(
        STEPS,BATCH,LR,WD,list(BETAS))
    assert opts["fixed"]==499 and opts["unused"]==96
    fit=report.read(path/"result.json")
    assert fit["settings"]==signature(opts) and fit["exact"]==list(range(101,111))
    assert fit["course"]==signature([a["course"] for a in fit["steps"]])
    assert fit["parameters"]==digest(R/path/"parameters.f32")==fit["steps"][-1]["parameters"]
    assert digest(R/path/"save100.pt")==fit["save"] and len(fit["steps"])==STEPS
    for j,a in enumerate(fit["steps"],1):
        assert j==a["step"] and all(math.isfinite(a[k]) and a[k]>=0 for k in ("loss","norm"))
        assert len(a["correct"])==6 and all(0<=c<=BATCH for c in a["correct"])
        t["training"].append(dict(**meta,step=j,loss=a["loss"],norm=a["norm"],batch=a["course"],
                   weights=a["parameters"],**{"correct_"+str(p+1):v for p,v in enumerate(a["correct"])}))
    names=("steps","lr","wd","batch","model","width","count","fixed","unused","state","holdout","hand","parent")
    record=dict(**meta,**{k:opts[k] for k in names},final=fit["parameters"],course=fit["course"],
                seconds=fit["seconds"],proof=fit["save"],setup=signature(opts),exact=len(fit["exact"]),
                **opts["code"])
    t["fits"].append(record)
    assert opts["fresh"]==SEAL
    original=report.read(parent(Path(),mode,i)/"result.json")
    assert original["course"]==record["course"]
    return record




def examine(t,method,i):
    folder=directory(Path(),method,i)
    if not (R/folder/"result.json").is_file():
        return {}
    check_fit(folder,i,method,t)
    if not (R/folder/"conditions.json").is_file():
        return {}
    registered=report.read(folder/"conditions.json")
    assert registered==metadata(R,method,i)
    markers={}
    full={}
    for arm in ARMS:
        for split in SPLITS:
            rates={}
            hashes={}
            meta=dict(seed=i,kind=method,arm=arm,deck=split)
            for panel in TRIALS:
                f=paths(R,method,i,panel,split,arm)
                if not f.is_file():
                    continue
                log=report.read(f.relative_to(R))
                markers[arm+"_"+split+"_"+panel]=digest(f)
                stats,actions,pairs=check(log,f,registered,arm,split,panel)
                hashes[panel]=log["evidence"]
                fields=dict(**meta,panel=panel)
                rates[panel]=stats
                t["panels"].append(dict(**fields,**stats,seconds=log["seconds"],
                    deck_sha=log["inputs"]["scene"],trace=log["trace"],evidence=hashes[panel],
                    source=digest(f)))
                for n in range(len(pairs["complete"])):
                    t["pairs"].append(dict(**fields,pair=n,**{k:int(x[n]) for k,x in pairs.items()}))
                for key,v in actions.items():
                    t["boards"].append(dict(**fields,stage=key,
                        **{k:int(x.sum()) for k,x in v.items() if k not in ("choose","target","hit","first")},
                        proposals=len(v["choose"]),delivered=int((v["first"]>0).sum())))
            if len(rates)==len(TRIALS):
                assert all(hashes[k]==hashes["single"] for k in ("sham","delay","restart"))
                val=result(rates)
                t["decisions"].append(dict(**meta,**val))
                full[arm,split]=val
    if (R/folder/"exam.json").is_file():
        # An evaluator can finish while the inventory is being read. Defer
        # the final comparison unless every referenced board was available.
        if len(full)==4:
            final=report.read(folder/"exam.json")
            assert final==dict(config=signature(registered),trials=markers)
            for split in SPLITS:
                a=full["original",split]
                b=full["contrast",split]
                gains={k:b[k]-a[k] for k in MINIMUM}
                safe=int(b["unsafe"]<=a["unsafe"])
                passed=safe and min(gains.values())>=-3 and gains["crowd"]>=20
                t["change"].append(dict(seed=i,kind=method,deck=split,**gains,safe=safe,
                        enough=int(b["crowd"]>=80),improved=int(passed),overall=b["passed"]))
            return full
    return {}


def emit():
    assert signature(both_decks())==SEAL
    t=defaultdict(list)
    for i in (1,2,3):
        x,y=[examine(t,m,i) for m in KINDS]
        these=[u for u in t["fits"] if u["seed"]==i]
        assert len({(u["model"],u["course"],u["hand"]) for u in these})<=1
        for k in x:
            if k in y:
                t["effects"].append(dict(seed=i,arm=k[0],deck=k[1],**compare(x[k],y[k])))
    print("SIGNPOSTR",len(t["fits"]),len(t["decisions"]),len(t["pairs"]))
    for key,rows in t.items():
        if not rows:
            continue
        width=dict(pairs=6000,training=2800).get(key,len(rows))
        for j in range(0,len(rows),width):
            suffix=("_%02d"%(j//width+1)) if key in ("pairs","training") else ""
            report.output("signpostr_"+key+suffix+".csv",rows[j:j+width])


if __name__=="__main__":
    emit()

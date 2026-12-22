"""LIMELIGHTR. Public spelling and attention measurements with no private pages or weights."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import limelightr_fit as study
from limelightr_fit import signature,digest,task


def get(p):
    return report.read(p.relative_to(report.DATA))


def check(t,a,i):
    h=report.DATA
    p=study.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=study.config(h,a,i,get)
    assert get(p/"settings.json")==cfg
    base=dict(actor=a,seed=i)
    t["inputs"].append(dict(**base,pins=cfg["reader"],count=cfg["weights"],steps=cfg["steps"],lessons=signature(cfg['course_hash']),
            schedule=cfg["order"],study=cfg["registered"],view=cfg["version"],
            parent=cfg["parent"],code=signature(cfg["code"]),settings=signature(cfg)))
    for m in task.MODES:
        q=p/m
        if not (q/"real.json").exists():
            continue
        doc=get(q/"real.json")
        assert doc["replay"] and doc["settings"]==signature(cfg) and doc["arm"]=="real"
        assert doc["early"]==digest(q/"real0100.pt") and doc["checkpoint"]==digest(q/"real0768.pt")
        assert doc["stats"][-1]["weights"]==doc["weights"] and doc["stats"][-1]["step"]==768
        t["fit"].append(dict(**base,mode=m,checkpoint=doc["checkpoint"],weights=doc["weights"],
           early=doc["early"],replay=doc["proof"],seconds=doc["seconds"],ledger=digest(q/"real.json")))
        for row in doc["stats"]:
            t["history"].append(dict(**base,mode=m,**row))
    if not (p/"result.json").exists():
        return
    saved=get(p/"result.json")
    assert saved["settings"]==signature(cfg)
    assert saved["fits"]=={m:digest(p/m/"real.json") for m in task.MODES}
    restored=int((p/"restart.json").exists())
    if restored:
        assert get(p/"restart.json")==study.proof(p,saved)
    blocks={m:get(p/(m+"_exam.json")) for m in task.HOLD}
    assert signature(blocks)==saved["observations"] and study.summary(blocks)==saved["tests"]
    for name in ("prior","timely"):
        for part,ref in get(study.first.folder(h,a,i)/(name+"_exam.json")).items():
            assert blocks[name][part]==ref
    for part in task.SETS:
        keys={(x["j"],x["side"]):signature(x) for x in task.challenge(part)}
        z=saved["tests"][part]
        assert (z["gate"],z["advantage"])==study.limits(z["scores"],part)
        t["decision"].append(dict(**base,panel=part,restored=restored,gate=z["gate"],
            advantage=z["advantage"],met=z["gate"]*restored,won=z["advantage"]*restored,
            totals=signature(z),evidence=digest(p/"result.json")))
        for mode in task.HOLD:
            rows=blocks[mode][part]
            assert all(keys[(x["j"],x["side"])]==x["input"] for x in rows)
            t["summary"].append(dict(**base,panel=part,mode=mode,restored=restored,
                **z["scores"][mode],proof=signature(rows)))
            for row in rows:
                t["probes"].append(dict(**base,panel=part,mode=mode,**row))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in study.PARENTS:
            check(t,a,i)
    for k,rows in t.items():
        n=1700 if k=="probes" else 750
        for j in range(0,len(rows),n):
            file="limelightr_"+k+"_%02d.csv"%(j//n+1)
            report.output(file,rows[j:j+n])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("LIMELIGHTR",len(t["inputs"]),len(t["fit"]),len(t["decision"]),len(t["probes"]))


if __name__=="__main__":
    emit()

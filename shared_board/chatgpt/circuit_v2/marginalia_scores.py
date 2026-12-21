"""Trace AUTOGRAPH through page contact. No texts, private renderings or location identifiers."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import marginalia_run as study
from marginalia_measure import (ACTIONS,FEATURES,SALT,signature,seal,N,EVENTS,MODES,FRESH,aggregate)
from marginalia_run import (folder,prior,design,digest,collect,course,confirmed,CHECK,PARENTS)

ROOT=report.DATA


def get(p):
    return report.read(p.relative_to(ROOT))


def evidence(t,a,i):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==design(ROOT,a,i) and cfg["holdout"]==seal()
    tag=dict(arm=a,seed=i)
    t["settings"].append(dict(**tag,receipt=digest(p/"settings.json"),
        **{k:v for k,v in cfg.items() if k not in ("arm","seed","views","files","practice","reserved","replay")},
        **{"file_"+k:v for k,v in cfg["files"].items()},
        **{"source_"+k:v for k,v in cfg["views"].items()}))
    coeff=None
    for stage,panels in (("development",MODES),("test",FRESH)):
        checks=[]
        for name in panels:
            q=p/(name+".json")
            if not q.exists():
                return
            main=prior(ROOT,a,i)/(name+".json")
            base=get(main)
            assert base["proof"]==digest(main.with_suffix(".private"))
            assert digest(main)==cfg["views"][name]
            record=get(q)
            assert record["panel"]==name and record["config"]==signature(cfg)
            assert record["model"]==signature(coeff)
            rows=collect(p,ROOT,a,i,name,record)
            t["panels"].append(dict(**tag,phase=stage,panel=name,receipt=digest(q),
                reports=record["records"],words=record["words"],seconds=record["seconds"],**record["sizes"]))
            t["light"].extend(dict(**tag,panel=name,**r) for r in record["light"])
            for d,paths in record["trace"].items():
                for event,r in paths.items():
                    t["states"].append(dict(**tag,panel=name,draw=int(d),event=event,
                          first=r["memory"],proposed=r["after"],chosen=r.get("actual",""),**r["end"]))
            t["records"].extend(dict(**tag,**r) for r in rows)
            checks.extend(rows)
        assert len(checks)==4*N*len(EVENTS)
        if stage=="development":
            if not (p/"fit.json").is_file():
                return
            fit=get(p/"fit.json")
            assert fit==course(p,checks,i)
            coeff=fit["weights"]
            for method,w in coeff.items():
                t["fits"].append(dict(**tag,method=method,proof=digest(p/"fit.json"),
                     settings=fit["settings"],training=fit["training"],n=fit["count"],
                     **dict(zip((*FEATURES,"bias"),w,strict=True))))
            continue
        if not (p/"result.json").is_file():
            return
        final=get(p/"result.json")
        assert final==confirmed(p,checks,coeff,i)
        body=aggregate(checks,coeff,i)
        assert signature(body["choices"])==final["choices"]
        t["choices"].extend(dict(**tag,**r) for r in body["choices"])
        t["totals"].extend(dict(**tag,**r) for r in body["summary"])
        replay=int((p/"restart.json").is_file())
        if replay:
            assert get(p/"restart.json")==dict(source=digest(p/"result.json"),repeated=N*len(CHECK),
                                            checks=[list(row) for row in CHECK])
        s=final["decision"]
        t["decision"].append(dict(**tag,replayed=replay,complete=replay*s["passed"],
                 result=digest(p/"result.json"),**s))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            evidence(t,a,i)
    print("MARGINALIA",len(t["settings"]),len(t["panels"]),len(t["records"]),len(t["decision"]))
    for k,v in t.items():
        limit=315 if k=="records" else 1350
        for j in range(0,len(v),limit):
            report.output("marginalia_"+k+"_%02d.csv"%(1+j//limit),v[j:j+limit])


if __name__=="__main__":
    emit()

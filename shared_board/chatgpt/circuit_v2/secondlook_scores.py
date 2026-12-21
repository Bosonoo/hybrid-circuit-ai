"""Verify SECONDLOOK source and restart receipts. Export metrics and hashes only."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from secondlook_run import (src,setup,folder,material,sig,digest,MODELS,RESTART,measure,totals,EVENTS)

ROOT=report.DATA


def get(path):
    return report.read(path.relative_to(ROOT))


def evidence(t,a,i,deck):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").is_file():
        return
    key=dict(arm=a,seed=i)
    origin=src.folder(ROOT,a,i)
    prior=get(origin/"result.json")
    cfg=get(p/"settings.json")
    assert cfg==setup(ROOT,a,i,deck)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
                           **{"code_"+u:v for u,v in cfg["code"].items()}))
    records=[]
    checks=[]
    hashes=[]
    for j in range(cfg["n"]):
        path=p/("case%02d.json"%j)
        if not path.exists():
            break
        x=get(path)
        y=get(origin/path.name)
        assert x["config"]==sig(cfg) and j==y["index"]==x["index"]
        assert x["parent"]==prior["proof"][j]==digest(origin/path.name)
        rows,pairs,crossed=measure(x["record"],y["record"],j)
        hashes.append(digest(path))
        t["files"].append(dict(**key,j=j,source=x["parent"],proof=hashes[-1],
                         seconds=x["seconds"],views=len(rows),cases=len(crossed)))
        for e in EVENTS:
            detail=x["record"][e]
            t["sites"].append(dict(**key,j=j,event=e,eligible=detail["eligible"],
                   bank_equal=detail.get("bank_equal",-1),recent_equal=detail.get("recent_equal",-1),
                   distinct=detail.get("distinct",0)))
        for name,values in (("views",rows),("forecasts",pairs),("exchanges",crossed)):
            t[name].extend(dict(**key,**v) for v in values)
        records.extend(pairs)
        checks.extend(crossed)
    if not (p/"result.json").exists():
        return
    result=get(p/"result.json")
    summary=totals(records,checks)
    assert result==dict(setup=sig(cfg),proof=hashes,records=sig(records),
                         crosses=sig(checks),summary=summary)
    restored=int((p/"restart.json").is_file())
    if restored:
        assert get(p/"restart.json")==dict(proof=digest(p/"result.json"),repeated=list(RESTART))
    for name,rows in summary.items():
        t[name].extend(dict(**key,**r) for r in rows)
    t["finished"].append(dict(**key,checked=restored,receipt=digest(p/"result.json"),
                         histories=len(hashes),forecasts=len(records),interventions=len(checks)))


def emit():
    if not any(ROOT.glob("v2secondlook*/settings.json")):
        return
    deck=material(ROOT)
    tables=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            evidence(tables,a,i,deck)
    print("SECONDLOOK",len(tables["files"]),len(tables["views"]),len(tables["finished"]))
    for k,rows in tables.items():
        for j in range(0,len(rows),1400):
            report.output("secondlook_"+k+"_%02d.csv"%(1+j//1400),rows[j:j+1400])


if __name__=="__main__":
    emit()

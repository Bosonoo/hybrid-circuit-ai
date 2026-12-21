"""OWNVOICE. Validate all receipts before fitting the diagnostic reader."""
from collections import defaultdict
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ownvoice_read import evaluate,panel,TOTAL,FIELDS,GUIDES
from ownvoice_run import settings,folder,parent,MODELS,digest,sig,STEPS

ROOT=report.DATA


def load(path):
    return report.read(path.relative_to(ROOT))


def one(t,a,i):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    opts=load(p/"settings.json")
    assert opts==settings(ROOT,a,i)
    t["settings"].append(dict(**{k:v for k,v in opts.items() if k!="code"},**opts["code"]))
    rows=[]
    observations=[]
    tags=[]
    q=parent(ROOT,a,i)/"proposals"
    prior=load(q/"result.json")
    tag=dict(arm=a,seed=i)
    for j in range(TOTAL):
        stem="trial%02d"%j
        local=p/(stem+".json")
        if not local.exists():
            continue
        trace=load(local)
        ref=q/"held"/("case%02d.json"%j)
        assert prior["files"]["held"+str(j)]==digest(ref)==trace["source"]
        earlier=load(ref)["visits"]["open"]
        assert earlier["image"]==trace["image"] and trace["role"]==earlier["initial"]
        assert trace["setup"]==sig(opts) and trace["parity"]==1 and (trace["j"],trace["form"])==(j,j%4)
        assert 0.<trace["seconds"] and digest(p/(stem+".private"))==trace["signals"]
        x=load(p/(stem+".private"))
        assert set(x)==set(FIELDS) and x["prior"]==x["cut"]==[x["prior"][0]]*6
        for index,b in enumerate(trace["alternatives"]):
            assert b["trial"]==index
            assert b["beginning"]==earlier["first_scores"]
            assert b["same"] and b["shift"]==0 and 1<=b["used"]<=STEPS
            assert math.isfinite(b["pressures"]) and b["pressures"]>=0
            if index<GUIDES:
                assert b["item"]==index and b["stopped"]
            else:
                before=earlier["sample"+str(index-GUIDES)]
                assert b["word"]==before["answer"] and b["stopped"]==before["ended"]
                assert b["item"]==before["item"] and b["used"]==before["used"]
            t["visits"].append(dict(**tag,j=j,**b))
        t["sources"].append(dict(**tag,j=j,**{k:v for k,v in trace.items() if k not in ("j","alternatives")},
                                   trace=digest(local)))
        rows.append(trace)
        tags.append(digest(local))
        observations.append(x)
    if not (p/"result.json").exists():
        return
    assert load(p/"result.json")==dict(settings=sig(opts),records=tags)
    details=evaluate(rows,observations)
    checked=panel(details)
    for row in details:
        t["read"].append(dict(**tag,**row))
    for r in checked:
        t["totals"].append(dict(**tag,**r))
    score={u["view"]:u for u in checked if u["group"]=="fresh"}
    valid=int(all(x["equal"]==6*x["n"] for x in checked))
    t["decisions"].append(dict(**tag,receipt=digest(p/"result.json"),parity=valid,
           log_read=score["post"]["qualifies"],change_read=score["gain"]["qualifies"],
           predicted=int(score["gain"]["scripted"]>28),pass_diagnostic=int(valid and
              max(score["post"]["qualifies"],score["gain"]["qualifies"]))))


def emit():
    if not any(ROOT.glob("v2ownvoice*/settings.json")):
        return
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            one(t,a,i)
    print("OWNVOICE",len(t["visits"]),len(t["decisions"]))
    for k,rows in t.items():
        n=1200 if k!="read" else 3500
        for j in range(0,len(rows),n):
            report.output("ownvoice_"+k+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()

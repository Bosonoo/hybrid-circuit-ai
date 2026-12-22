"""Export costs, ablations, individual opportunities and restart receipts, without text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import placemarkr_run as r
from placemarkr_run import task,signature,digest,cell


def get(p):
    return report.read(p.relative_to(report.DATA))


def check(t,a,i):
    p=r.folder(report.DATA,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=r.config(report.DATA,a,i,get)
    assert cfg==get(p/"settings.json")
    t["inputs"].append(dict(actor=a,seed=i,settings=signature(cfg),parent=cfg["parent"],code=signature(cfg["code"]),
                     protocol=cfg["study"],amount=cell.SIZE,ridge=cfg["ridge"],cost=cfg["price"]))
    if not (p/"fit.json").exists():
        return
    fit=get(p/"fit.json")
    assert fit["config"]==signature(cfg) and len(fit["lessons"])==192
    parent=r.first.folder(report.DATA,a,i)
    assert get(parent/"fit.json")["lessons"]==fit["lessons"]
    for row in fit["lessons"]:
        assert row["utility"]==row["granted"]-row["direct"]
        t["lessons"].append(dict(actor=a,seed=i,**row))
    for mode,x in fit["coefficients"].items():
        t["fit"].append(dict(actor=a,seed=i,mode=mode,**x))
    rows=[]
    for v in task.PANELS:
        for d in (0,1):
            file=p/(v+str(d)+".json")
            if not file.exists():
                continue
            block=get(file)
            assert len(block)==48*len(cell.ROUTES)
            r.compare_rows(block,get(parent/(v+str(d)+".json")))
            source=get(r.before.folder(report.DATA,a,i)/(v+str(d)+".json"))
            replies={(x["task"],x["j"],x["path"]):x for x in source["outcomes"] if x["mode"]=="timely"}
            for x in block:
                assert (x["actor"],x["seed"],x["panel"],x["draw"])==(a,i,v,d)
                assert x["look"]==int(x["drive"]>0.)
                b=replies[x["task"],x["j"],"own" if x["look"] else "denied"]
                assert x["choice"]==b["word"] and x["selected"]==b["ok"]
            rows.extend(block)
    t["cases"].extend(rows)
    if not (p/"result.json").exists():
        return
    doc=get(p/"result.json")
    assert doc==r.total(cfg,fit,rows,get(parent/"result.json"))
    restart=int((p/"restart.json").exists())
    if restart:
        assert get(p/"restart.json")==r.proof(p,doc)
    for mode,u in doc["out"].items():
        t["summary"].append(dict(actor=a,seed=i,mode=mode,live=int(mode=="full"),restart=restart,
                    **u["total"],**doc["subset"][mode],gap10=doc["gap"][mode],best10=doc["hindsight10"]))
        for k,z in u["tasks"].items():
            t["tasks"].append(dict(actor=a,seed=i,mode=mode,task=k,restart=restart,**z))
    t["decision"].append(dict(actor=a,seed=i,restart=restart,met=doc["advantage"],passed=restart*doc["revision"],extra10=doc["extra10"],kept=doc["kept"],
           place=doc["detail"]["place"],ending=doc["detail"]["ending"],ending_gain=doc["endings"],
           names_retained=doc["retained"],protected=doc["protected"],result=digest(p/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in r.PARENTS:
            check(t,a,i)
    for key,rows in t.items():
        n=1300
        for j in range(0,len(rows),n):
            name="placemarkr_"+key+"_%02d.csv"%(1+j//n)
            report.output(name,rows[j:j+n])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("PLACEMARKR",len(t["inputs"]),len(t["cases"]),len(t["decision"]))


if __name__=="__main__":
    emit()

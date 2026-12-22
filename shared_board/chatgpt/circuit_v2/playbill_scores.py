"""Recheck all paired deposits and query masks. Each bit is one phrasing."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import playbill_run as r
from playbill_run import lab,signature,digest,task


def get(p):
    return report.read(p.relative_to(report.DATA))


def check(t,a,i):
    h=report.DATA
    p=r.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=r.settings(h,a,i,get)
    assert get(p/"settings.json")==cfg
    t["sources"].append(dict(actor=a,seed=i,settings=signature(cfg),source=cfg["parent"],
                              study=cfg["prompt"],code=signature(cfg["code"])))
    if not (p/"result.json").exists():
        return
    rows=get(p/"grid.json")
    doc=get(p/"result.json")
    assert doc==r.finish(cfg,rows)
    previous={(m,panel,x["j"],x["side"],x["what"]):x for m in task.HOLD
           for panel,block in get(lab.folder(h,a,i)/(m+"_exam.json")).items() for x in block}
    for x in rows:
        parent=previous[x["mode"],x["panel"],x["j"],x["side"],x["task"]]
        b=x["earlier"]
        assert parent["spelling"]==(x["exact"]>>b)&1 and parent["strongest"]==(x["focus"]>>b)&1
        t["grid"].append(dict(actor=a,seed=i,**x))
    restored=int((p/"restart.json").is_file())
    if restored:
        assert get(p/"restart.json")==r.proof(p,doc)
    for s in doc["summary"]:
        t["summary"].append(dict(actor=a,seed=i,restored=restored,**s))
    for m,result in doc["results"].items():
        t["decision"].append(dict(actor=a,seed=i,restored=restored,mode=m,**result,proof=digest(p/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in r.PARENTS:
            check(t,a,i)
    for k,rows in t.items():
        n=7450 if k=="grid" else 3800
        for j in range(0,len(rows),n):
            name="playbill_"+k+"_%02d.csv"%(1+j//n)
            report.output(name,rows[j:j+n])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("PLAYBILL",len(t["sources"]),len(t["grid"]),len(t["decision"]))


if __name__=="__main__":
    emit()

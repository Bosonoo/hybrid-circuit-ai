"""FORELEAF. Derive all scores from the actual private trajectories."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreleaf_run as m
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i,k):
    p=m.ending.original(h,a,i,k)
    r=m.ending.folder(h,a,i,k)
    q=m.folder(h,a,i,k)
    if not (q/"settings.json").is_file():
        return
    cfg=get(q/"settings.json")
    assert cfg==m.design(h,a,i,k,get)
    tag=dict(actor=a,seed=i,course=k)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","replay")},
           **cfg["code"],config=m.digest(q/"settings.json")))
    items=[]
    for panel in m.PANEL:
        for d in m.DOUBLES:
            path=m.item(q,panel,d)
            if not path.is_file():
                continue
            trials,cases=m.verify(q,p,r,cfg,panel,d,get)
            items.extend(trials)
            rec=get(path)
            new=dict(**tag,panel=panel,draw=d)
            t["sources"].append(dict(**new,elapsed=rec["elapsed"],raw=rec["proof"],
                   result=m.digest(path),scores=rec["trials"],state=rec["input"]["endpoint"]))
            for v in trials:
                j=v["j"]
                arm=v["target"]
                ch=cases[arm]
                sample=ch["contacts"][j]
                t["choices"].append(dict(**tag,**{key:s for key,s in v.items() if key!="values"},
                   **{key:s for key,s in sample.items() if key!="look"},
                   **{"look_"+key:s for key,s in sample["look"].items()},
                   seen=ch["read"]["own"][j]["exact"],other=ch["read"]["other"][j]["exact"],
                   head=ch["head"],reply=m.signature(ch["answers"]["chosen"][j]),
                   end=ch["after"]["chosen"]))
                for key,val in v["values"].items():
                    t["cases"].append(dict(**new,j=j,target=arm,arm=key,**val))
    if not (q/"result.json").is_file():
        return
    doc=get(q/"result.json")
    if len(items)!=384:
        # A live writer can finish between the inventory and the last panel.
        return
    assert doc==m.finish(q,items)
    complete=int((q/"restart.json").is_file())
    if complete:
        assert get(q/"restart.json")==m.proof(q)
    totals,pairs=m.c.summary(items)
    out=dict(**tag,restart=complete)
    t["totals"].extend(dict(**out,**v) for v in totals)
    t["pairs"].extend(dict(**out,**v) for v in pairs)
    t["decisions"].append(dict(**out,**doc["decision"],data=m.digest(q/"result.json"),
                          cleared=complete*doc["decision"]["passed"]))


def emit():
    d=defaultdict(list)
    for i in (1,2,3):
        for k in m.COURSES:
            for a in m.PARENTS:
                inspect(d,report.DATA,a,i,k)
    for key,rows in d.items():
        chunk=dict(choices=768,cases=4608,settings=32).get(key,1300)
        for j in range(0,len(rows),chunk):
            name="foreleaf_"+key+"_%02d.csv"%(j//chunk+1)
            report.output(name,rows[j:j+chunk])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("FORELEAF",len(d["settings"]),len(d["choices"]),len(d["decisions"]))


if __name__=="__main__":
    emit()

"""TURNPAGE. Recount scored continuation and shorter forks. No language model inference."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnpage_run as run
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def measure(t,h,a,i):
    p=run.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    tag=dict(actor=a,seed=i)
    cfg=get(p/"settings.json")
    assert cfg==run.settings(h,a,i)
    t["settings"].append(dict(**tag,release=cfg["release"],model=run.signature(cfg["model"]),
         setup=run.digest(p/"settings.json"),old=cfg["old"],saturated=cfg["saturated"],
         comparison=cfg["comparison"],**{"source_"+k:v for k,v in cfg["code"].items()}))
    for v in run.FRESH:
        f=p/(v+".json")
        if f.exists():
            q=get(f)
            assert q["config"]==run.signature(cfg)
            assert q["words"]==run.digest(p/(v+".private"))
            t["panels"].append(dict(**tag,panel=v,seconds=q["seconds"],light=run.signature(q["light"]),
               records=q["records"],private_proof=q["words"],details=run.digest(f)))
    if not (p/"result.json").is_file():
        return
    w=get(run.base.folder(h,a,i)/"fit.json")["weights"]
    done,marks,_=run.verified(h,a,i,cfg,w,get)
    assert done==get(p/"result.json")
    fresh=int((p/"restart.json").is_file())
    if fresh:
        assert get(p/"restart.json")==run.replay(p)
    sig=dict(**tag,restart=fresh)
    t["trials"].extend(dict(**sig,**r) for r in marks)
    t["totals"].extend(dict(**sig,**r) for r in done["summary"])
    t["decisions"].append(dict(**sig,**done["decision"],earlier_gate=done["original"]["passed"],
        outcome=run.digest(p/"result.json"),source=done["proof"],qualified=fresh*done["decision"]["passed"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in run.PARENTS:
            measure(t,report.DATA,a,i)
    for k,rows in t.items():
        for j in range(0,len(rows),1008):
            name="turnpage_"+k+"_%02d.csv"%(1+j//1008)
            report.output(name,rows[j:j+1008])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("TURNPAGE",len(t["settings"]),len(t["trials"]),sum(r["restart"] for r in t["decisions"]))


if __name__=="__main__":
    emit()

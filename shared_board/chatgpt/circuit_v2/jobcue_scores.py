"""JOBCUE. Public numeric evidence and replay coverage. Text remains outside the archive."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import jobcue_run as run
import jobcue_cases as c
from jobcue_run import digest
import report

H=report.DATA


def read(p):
    return report.read(p.relative_to(H))


def gather(t,a,i):
    p=run.folder(H,a,i)
    if not (p/"settings.json").is_file():
        return
    root,first,_,cfg=run.setup(H,a,i,read)
    assert read(p/"settings.json")==cfg
    tag=dict(actor=a,seed=i)
    t["settings"].append(dict(**{k:x for k,x in cfg.items() if k not in ("files","replay")},
            code=c.signature(cfg["files"]),source=digest(p/"settings.json")))
    panel={}
    for part in c.PANELS:
        if not (p/(part+".json")).exists():
            continue
        groups,items,stats=run.verify(p,root,first,part,read)
        meta=read(p/(part+".json"))
        if part==run.anchor.REPLAY[0]:
            again=groups[run.anchor.REPLAY[1]]
        panel[part]=stats
        keys=dict(**tag,panel=part)
        t["panels"].append(dict(**keys,**{k:y for k,y in meta.items() if k!="stats"},
                  output=digest(p/(part+".json"))))
        for kind,rows in [("items",items),*stats.items()]:
            t[kind].extend(dict(**keys,**y) for y in rows)
    if not (p/"result.json").exists():
        return
    r=read(p/"result.json")
    assert r==run.finish(p,panel)
    verified=(p/"restart.json").exists()
    if verified:
        assert read(p/"restart.json")==run.receipt(p,again)
    t["verdict"].append(dict(**tag,**r["decision"],source=digest(p/"result.json"),
                    replay=digest(p/"restart.json") if verified else "pending"))


def emit():
    t=defaultdict(list)
    assert c.seal()==run.SEAL
    for a in c.site.PARENTS:
        for i in (1,2,3):
            gather(t,a,i)
    for name,rows in t.items():
        for j in range(0,len(rows),1400):
            report.output("jobcue_"+name+"_%02d.csv"%(1+j//1400),rows[j:j+1400])
    print("JOBCUE",len(t["settings"]),len(t["panels"]),len(t["items"]),len(t["verdict"]))


if __name__=="__main__":
    emit()

"""READIN. Recorded evidence and controls with no public answer text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import readin_run as run
from readin_run import g,digest


def evidence(h,take):
    t=defaultdict(list)
    for i in (1,2,3):
        for a in g.PARENTS:
            for k in g.COURSES:
                p=run.folder(h,a,i,k)
                root=run.old.folder(h,a,i,k)
                if not (p/"settings.json").is_file():
                    continue
                cfg=take(p/"settings.json")
                assert take(root/"settings.json")["model"]==cfg["weights"]
                assert cfg==run.settings(h,a,i,k)
                t["settings"].append(dict(**{u:v for u,v in cfg.items() if u!="code"},
                    **{"code_"+u:v for u,v in cfg["code"].items()},source=digest(p/"settings.json")))
                for mode in g.PAGES:
                    tag=dict(actor=a,seed=i,course=k,mode=mode)
                    q=p/(mode+".json")
                    if not q.is_file():
                        continue
                    doc,rows,meta=run.verify(p,root,mode,take)
                    check=p/(mode+"_restart.json")
                    resumed=check.is_file()
                    if resumed:
                        assert take(check)==run.receipt(p,mode,doc)
                    t["results"].append(dict(**tag,**meta["score"],seconds=meta["seconds"],restarted=int(resumed),
                         base=meta["parent"],replay=meta["parent_replay"],table=meta["table"],
                         private_digest=meta["results"],saved=g.signature(meta["states"]),
                         restart=digest(check) if resumed else "pending",proof=digest(q)))
                    for key,lines in rows.items():
                        t[key].extend(dict(**tag,**x) for x in lines)
    return t


def emit():
    t=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,records in t.items():
        size=640 if k=="evidence" else 1600
        for j in range(0,len(records),size):
            report.output("readin_"+k+"_%03d.csv"%(1+j//size),records[j:j+size])
    print("READIN",len(t["results"]),len(t["trials"]),sum(x["restarted"] for x in t["results"]))


if __name__=="__main__":
    emit()

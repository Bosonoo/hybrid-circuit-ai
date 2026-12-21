"""Signed aggregate QUOTATION comparisons including losses and calibration controls."""
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quotation_run as trial
from quotation_run import g,old,digest,read,folder
import report


def evidence(h,take):
    out=defaultdict(list)
    for i in (1,2,3):
        for a in g.PARENTS:
            for k in g.COURSES:
                p=folder(h,a,i,k)
                if not (p/"settings.json").is_file():
                    continue
                cfg=take(p/"settings.json")
                assert cfg==trial.settings(h,a,i,k)
                root=old.folder(h,a,i,k)
                out["settings"].append(dict(**{s:v for s,v in cfg.items() if s!="code"},
                    **{"code_"+x:v for x,v in cfg["code"].items()},proof=digest(p/"settings.json")))
                for mode in g.PAGES:
                    if not (p/(mode+".json")).is_file():
                        continue
                    doc,table,proof=trial.verified(p,root,mode,take)
                    verified=p/(mode+"_restart.json")
                    if verified.is_file():
                        assert take(verified)==trial.receipt(p,mode,doc)
                    tag=dict(actor=a,seed=i,course=k)
                    out["results"].append(dict(**tag,**proof["score"],source=proof["prior"],
                        pair=proof["results"],table=proof["tables"],seconds=proof["seconds"],
                        confirmed=int(verified.is_file()),restart=digest(verified) if verified.is_file() else "pending"))
                    for name,rows in table.items():
                        out[name].extend(dict(**tag,mode=mode,**v) for v in rows)
    return out


def emit():
    torch.set_num_threads(1)
    data=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for key,rows in data.items():
        n=1440
        for j in range(0,len(rows),n):
            report.output("quotation_"+key+"_%02d.csv"%(1+j//n),rows[j:j+n])
    print("QUOTATION",len(data["settings"]),len(data["results"]),len(data["items"]),
          sum(x["confirmed"] for x in data["results"]))


if __name__=="__main__":
    emit()

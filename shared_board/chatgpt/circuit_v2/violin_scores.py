"""VIOLIN. Numeric outcomes only. No released reply or model state."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import violin_run as study


def evidence(t,h,a,i,get):
    p=study.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=get(p/"settings.json")
    assert study.settings(h,a,i)==cfg
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("checks","code")},
         **{"code_"+k:v for k,v in cfg["code"].items()},replay=study.signature(cfg["checks"]),
         proof=study.digest(p/"settings.json")))
    if not (p/"result.json").is_file():
        return
    data=get(p/"result.json")
    rows=study.verify(p,study.encoding(h),data)
    key=dict(actor=a,seed=i)
    for table,observations in rows.items():
        t[table].extend(dict(**key,**r) for r in observations)
    replay=int((p/"restart.json").is_file())
    if replay:
        assert get(p/"restart.json")==study.check(p,study.read(p/"answers.private"))
    t["results"].append(dict(**key,**data["score"],**data["checkpoints"],confirmed=replay,
        seconds=data["seconds"],source=study.digest(p/"result.json"),measurement=data["grade"],
        receipt=data["text"],decision=replay*data["score"]["passed"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in study.PARENTS:
            evidence(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for name,records in t.items():
        for j in range(0,len(records),1100):
            report.output("violin_"+name+"_%02d.csv"%(1+j//1100),records[j:j+1100])
    print("VIOLIN",len(t["items"]),len(t["flips"]),len(t["results"]))


if __name__=="__main__":
    emit()

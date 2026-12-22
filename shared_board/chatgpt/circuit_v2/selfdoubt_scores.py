"""SELFDOUBT. Verify against both control routes and each signed pair before exporting numbers."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import selfdoubt_run as s
from selfdoubt_run import digest,signature,task,src,exam,summarize


def get(p):
    return report.read(p.relative_to(report.DATA))


def audit(t,a,i):
    h=report.DATA
    q=s.folder(h,a,i)
    if not (q/"result.json").exists():
        return
    cfg=s.config(h,a,i,get)
    assert cfg==get(q/"settings.json")
    doc=get(q/"result.json")
    assert doc["config"]==signature(cfg)
    result=summarize(doc["items"])
    assert doc==dict(config=doc["config"],items=doc["items"],**result)
    p=src.folder(h,a,i)
    active=get(p/"settings.json")
    rows={(x["j"],x["draw"],x["phase"]):x for x in doc["items"]}
    for j in task.VISITS:
        session,book=exam.extract(h,a,i,j,active,get)
        _,scoring,_=exam.count(book,a,i,j)
        for old in scoring:
            for phase in s.PHASES:
                z=rows[j,old["draw"],phase]
                for label in ("start","different","aside"):
                    assert old[label]==z[label]
                for label in ("own","deny","forced","strict","cases","proposed"):
                    assert old[phase+"_"+label]==z[{"cases":"exists","proposed":"request"}.get(label,label)]
    replay=q/"restart.json"
    if replay.exists():
        assert get(replay)==dict(settings=digest(q/"settings.json"),result=digest(q/"result.json"),
                                record=signature(doc))
    tag=dict(actor=a,seed=i,verified=int(replay.is_file()))
    t["sources"].append(dict(**tag,parent=cfg["restart"],result=digest(q/"result.json"),
              proof=digest(replay) if tag["verified"] else "pending",config=signature(cfg)))
    for name in ("items","pairs","summary"):
        t[name].extend(dict(**tag,**x) for x in doc[name])


def emit():
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            audit(t,a,i)
    for name,r in t.items():
        for j in range(0,len(r),480):
            report.output("selfdoubt_"+name+"_%02d.csv"%(1+j//480),r[j:j+480])
    print("SELFDOUBT",len(t["sources"]),len(t["items"]),len(t["pairs"]))


if __name__=="__main__":
    emit()

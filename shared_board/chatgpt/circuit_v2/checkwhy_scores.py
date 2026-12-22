"""CHECKWHY. Use only archived controls of completed SEQUEL writers. No new messages."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import checkwhy as gate
import sequel_run as run


def calc(h,a,i):
    path=run.folder(h,a,i)
    if not (path/"restart.json").exists():
        return None
    def fetch(p):
        return report.read(p.relative_to(h))
    cfg=fetch(path/"settings.json")
    assert cfg==run.spec(h,a,i)
    seal=run.digest(path/"settings.json")
    result=fetch(path/"result.json")
    proof=fetch(path/"restart.json")
    assert proof==run.receipt(result,path)
    openings=run.opening(h,a,i,fetch)
    events,pairs,index=run.extract(path,seal,openings,fetch,True)
    assert run.pack(events,pairs,index)==result
    names=("own","deny","forced")
    groups=defaultdict(dict)
    audits=[]
    for v in events:
        j,d,q,mode=(v[k] for k in ("j","draw","q","mode"))
        if mode not in names:
            continue
        x=fetch(path/(run.task.key(j,d,q,mode)+".json"))
        z=x["record"]["initial"]
        rec=dict(**v,first=x["record"]["first"],available=1,z=z,start=x["start"])
        groups[j,d,q][mode]=rec
        audits.append(dict(j=j,draw=d,q=q,mode=mode,proof=v["receipt"],first=rec["first"],
                      **{"v%d"%t:value for t,value in enumerate(z)}))
    rows,summary=gate.recount(groups)
    for rec in summary:
        original=result["table"][rec["panel"]]
        assert rec["available"]==original["available"]
        if rec["method"]=="own":
            assert rec["checks"]==original["asked"] and rec["new_name"]==original["own"]
    return audits,rows,summary


def emit():
    out=defaultdict(list)
    for i in (1,2,3):
        for a in run.task.old.ACTORS:
            docs=calc(report.DATA,a,i)
            if docs:
                for k,rows in zip(("record","policy","recount"),docs,strict=True):
                    for row in rows:
                        out[k].append(dict(actor=a,seed=i,**row))
    for k,rows in out.items():
        report.output("checkwhy_"+k+".csv",rows)
    print("CHECKWHY",len(out["policy"]),len(out["recount"]))


if __name__=="__main__":
    emit()

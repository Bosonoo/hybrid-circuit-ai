"""SEQUEL. Keep simulated device evidence and the two possible answers separate."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import sequel_run as run
from sequel_run import task,signature,digest


def inspect(t,h,a,i,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==run.spec(h,a,i)
    full=(p/"result.json").exists()
    replay=(p/"restart.json").exists()
    assert not replay or full
    seal=digest(p/"settings.json")
    tag=dict(actor=a,seed=i)
    starts=run.opening(h,a,i,load)
    events,rows,index=run.extract(p,seal,starts,load,full)
    t["sources"].append(dict(**tag,setup=seal,code=signature(cfg["codes"]),parent=cfg["reference"],
                  study=cfg["protocol"],observed=len(events),groups=len(rows),limit=cfg["limit"],ticks=cfg["ticks"],
                  completed=int(full),restored=int(replay),result=digest(p/"result.json") if full else ""))
    t["events"].extend(dict(**tag,**x) for x in events)
    t["pairs"].extend(dict(**tag,**x) for x in rows)
    if full:
        out=load(p/"result.json")
        assert out==run.pack(events,rows,index)
        if replay:
            assert load(p/"restart.json")==run.receipt(out,p)
        for name in ("plain","named","quiet"):
            t["summary"].append(dict(**tag,question=name,**out["table"][name],
                       restored=int(replay),qualified=int(replay)*out["table"]["passed"]))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in task.old.ACTORS:
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),800):
            file="sequel_"+key+"_%02d.csv"%(1+j//800)
            report.output(file,rows[j:j+800])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("SEQUEL",len(data["events"]),len(data["pairs"]),len(data["summary"]))


if __name__=="__main__":
    emit()

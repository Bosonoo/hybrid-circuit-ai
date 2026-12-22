"""AFTERTALK. Export only numerical responses and proof references."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import aftertalk_run as run
from aftertalk_run import digest,plan,task,signature


def part(t,h,a,i,get):
    p=run.folder(h,a,i)
    f=p/"settings.json"
    if not f.is_file():
        return
    cfg=get(f)
    assert cfg==dict(run.config(h,a,i,get),torch=cfg["torch"])
    complete=(p/"result.json").is_file()
    repeat=(p/"restart.json").is_file()
    tag=dict(actor=a,seed=i,complete=int(complete),restored=int(repeat))
    t["settings"].append(dict(**tag,setup=digest(f),opening=cfg["source"],reference=cfg["control"],
               case=cfg["lock"],prompts=cfg["words"],code=signature(cfg["code"]),tasks=cfg["trials"]))
    if not complete:
        assert not repeat
        return
    res=get(p/"result.json")
    rows,seal=run.verify(p,res,get)
    if repeat:
        assert get(p/"restart.json")==seal
    for phase in ("first","again"):
        path=p/(phase+".json")
        if path.exists():
            x=get(path)
            assert x==dict(**seal,seconds=x["seconds"]) and x["seconds"]>0
            t["timing"].append(dict(**tag,phase=phase,seconds=x["seconds"],evidence=digest(path)))
    t["decision"].append(dict(**tag,**seal,**res["decision"]))
    t["totals"].extend(dict(**tag,**b) for b in res["blocks"])
    t["trials"].extend(dict(**tag,**r) for r in rows)


def emit():
    h=report.DATA
    t=defaultdict(list)
    assert not sys.flags.optimize and plan.lock()==run.LOCK
    for i in (1,2,3):
        for a in task.c.ACTORS:
            part(t,h,a,i,lambda p:report.read(p.relative_to(h)))
    for k,rows in t.items():
        for j in range(0,len(rows),1600):
            name="aftertalk_%s_%02d.csv"%(k,j//1600+1)
            report.output(name,rows[j:j+1600])
            assert (report.HERE/"metrics"/name).stat().st_size<920000
    print("AFTERTALK",len(t["settings"]),len(t["decision"]),len(t["trials"]))


if __name__=="__main__":
    emit()

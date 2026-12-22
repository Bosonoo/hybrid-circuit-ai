"""PAGEFLIP. Public evidence for a physical inspection of either end of the writer's own work."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import pageflip_replay as run
from pageflip_replay import task,signature,digest,files


def inspect(t,h,a,i,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==run.config(h,a,i)
    seal=digest(p/"settings.json")
    checked=(p/"check.json").exists()
    if checked:
        assert load(p/"check.json")==dict(code=files(("pageflip_replay",)),setup=seal)
    fit=load(p/"fit.json") if (p/"fit.json").exists() else None
    if fit:
        assert fit["attempted"]==cfg["fit"]*2 and fit["shape"]==[cfg["independent"],2]
        assert fit["weights"]==digest(p/"contact.pt")
    full=(p/"result.json").exists()
    replay=(p/"restart.json").exists()
    assert not full or (checked and fit)
    assert not replay or full
    tag=dict(actor=a,seed=i)
    starts=run.opening(h,a,i,load)
    events,out=run.survey(p,seal,starts,load,full)
    t["sources"].append(dict(**tag,setup=seal,code=signature(cfg["code"]),base=cfg["base"]["setup"],
        fixed=cfg["lock"],conditions=len(task.EDGES),observed=len(events),labels=cfg["fit"]*2,
        calibration=fit["matched"] if fit else "",array=fit["flat"] if fit else "",
        contact=fit["weights"] if fit else "",checked=int(checked),completed=int(full),
        restored=int(replay),result=digest(p/"result.json") if full else ""))
    t["events"].extend(dict(**tag,**x) for x in events)
    if full:
        assert load(p/"result.json")==out
        if replay:
            assert load(p/"restart.json")==run.receipt(p,out)
        for row in out["totals"]["rows"]:
            t["summary"].append(dict(**tag,**row,restored=int(replay),qualified=int(replay)*out["totals"]["passed"]))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in task.c.ACTORS:
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),520):
            file="pageflip_"+key+"_%02d.csv"%(1+j//520)
            report.output(file,rows[j:j+520])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("PAGEFLIP",len(data["events"]),len(data["summary"]))


if __name__=="__main__":
    emit()

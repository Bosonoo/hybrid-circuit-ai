"""TIMECOPY. Examiner, provenance and paired change scores. No public drafts."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import timecopy_run as run
from timecopy_run import task,digest,signature


def inspect(data,h,a,i,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    home=run.old.folder(h,a,i)
    cfg=load(p/"settings.json")
    assert cfg==run.config(h,a,i)
    tag=dict(actor=a,seed=i)
    done=(p/"result.json").exists()
    again=(p/"restart.json").exists()
    assert not again or done
    seal=digest(p/"settings.json")
    events,out=run.collect_trials(p,home,seal,run.start(home,load),load,done)
    data["events"].extend(dict(**tag,**r) for r in events)
    data["sources"].append(dict(**tag,code=signature(cfg["code"]),setup=seal,old=cfg["parent"],cases=cfg["lock"],
         planned=cfg["branches"],recorded=len(events),parity=sum(r["earlier"] for r in events),
         complete=int(done),replayed=int(again),result=digest(p/"result.json") if done else ""))
    if done:
        assert out==load(p/"result.json")
        if again:
            assert load(p/"restart.json")==run.receipt(p,out)
        groups=out["counts"]
        data["histories"].extend(dict(**tag,**r) for r in groups["histories"])
        data["answers"].extend(dict(**tag,**r) for r in groups["rows"])
        data["summary"].append(dict(**tag,**groups["totals"],restored=int(again)))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in task.c.ACTORS:
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),650):
            file="timecopy_"+key+"_%02d.csv"%(1+j//650)
            report.output(file,rows[j:j+650])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("TIMECOPY",len(data["events"]),len(data["histories"]),len(data["summary"]))


if __name__=="__main__":
    emit()

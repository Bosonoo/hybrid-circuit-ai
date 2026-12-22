"""JOINLINER. Validate physical receipts, previous starts and frozen contact hashes."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from joinliner_review import connect
run=connect()
from joinliner_run import task,signature,digest


def inspect(t,h,a,i,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=load(p/"settings.json")
    assert cfg==run.config(h,a,i)
    full=(p/"result.json").exists()
    restored=(p/"restart.json").exists()
    assert not restored or full
    seal=digest(p/"settings.json")
    tag=dict(actor=a,seed=i)
    roots=run.opening(h,a,i,load)
    if not (p/"shuffle_weights.json").exists():
        assert not full
        return
    for arm in ("own","shuffle"):
        w=run.contact(i,arm)
        hit=lambda rows:sum(int(run.optics.vote(w,l,r)==bool(y)) for l,r,y in rows)
        rec=load(p/(arm+"_weights.json"))
        assert seal==rec["setup"] and rec["weights"]==w.tolist()
        assert hit(task.lessons())==rec["train"] and hit(task.lessons(True))==rec["challenge"]
        t["contact"].append(dict(**tag,arm=arm,width=len(w),correct=rec["train"],
             held=rec["challenge"],n=64,coefficients=signature(w.tolist())))
    ev,res,ends,changes=run.survey(p,seal,roots,load,full)
    t["borders"].extend(dict(**tag,**x) for x in ends)
    t["changes"].extend(dict(**tag,**x) for x in changes)
    t["settings"].append(dict(**tag,setup=seal,reference=cfg["reference"],weights=cfg["weights"],
        code=signature(cfg["code"]),fixed=cfg["protocol"],n=sum(len(task.sequence(x[3])) for x in task.SITES),
        events=len(ev),new=len(ends),baseline=cfg["reference_run"],limit=cfg["limit"],editor=cfg["editor"],complete=int(full),
        restored=int(restored),result=digest(p/"result.json") if full else ""))
    t["events"].extend(dict(**tag,**x) for x in ev)
    if full:
        assert load(p/"result.json")==res
        if restored:
            assert load(p/"restart.json")==run.stamp(p,res)
        totals=res["totals"]
        t["trials"].extend(dict(**tag,**r) for r in totals["trials"])
        for row in totals["detailed"]:
            t["boundary"].append(dict(**tag,**row,restored=int(restored),gate=int(restored)*totals["mechanical"]))
        for row in totals["rows"]:
            t["summary"].append(dict(**tag,**row,passed_editor=totals["editor"],passed_transfer=totals["transfer"],
                      purpose=totals["purpose"],safe=totals["safety"],full=totals["full"],
                      restored=int(restored),old_gate=totals["passed"],qualified=int(restored)*totals["both"]))


def emit():
    data=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for a in task.c.ACTORS:
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),520):
            name="joinliner_"+key+"_%02d.csv"%(j//520+1)
            report.output(name,rows[j:j+520])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("JOINLINER",len(data["events"]),len(data["summary"]))


if __name__=="__main__":
    emit()

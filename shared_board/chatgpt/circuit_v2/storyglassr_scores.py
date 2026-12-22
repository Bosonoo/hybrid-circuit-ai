"""STORYGLASSR. Expose decisions, controls and receipts without source or generated text."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import storyglassr_run as run
import report
from storyglassr_run import task,prior,first,parent,signature,digest


def part(data,h,a,i,k,get):
    p=run.folder(h,a,i,k)
    if not (p/"settings.json").is_file():
        return
    c=get(p/"settings.json")
    assert c==dict(run.config(h,a,i,k,get),torch=c["torch"])
    tag=dict(writer=a,seed=i,course=k,replayed=int((p/"restart.json").is_file()))
    base=digest(p/"settings.json")
    data["settings"].append(dict(**tag,setup=base,prior=c["prior"],writer_setup=c["settings"],
             split=c["lock"],files=signature(c["code"]),ridge=c["ridge"],cost=c["fee"],random=c["random"]))
    if not (p/"screen.json").is_file():
        return
    rows,w,ref=run.saved(h,a,i,k,get)
    s=get(p/"screen.json")
    assert s==run.screen(rows,i,w,base)
    fit=s["fit"]
    trained=digest(p/"screen.json")
    data["contact"].append(dict(**tag,record=trained,choices=s["decisions"],
         n=len(fit["vocab"]),contact=signature(fit),examples=len(rows)//2))
    panels={b:rows[:192] for b in task.SETS}
    for name in ("screen",*task.SETS):
        arrived=rows if name=="screen" else panels[name]
        if name!="screen":
            for o in (z for z in run.ORDERS if z[0]==name):
                file=run.shot(p,o)
                if not file.is_file():
                    break
                point=get(file)
                block,panel,d,q=o
                inputs=run.spec(o,base,trained,ref[panel,d,q]["trial"])
                arrived.extend(run.confirm(point,inputs,w,fit))
                r=point["result"]
                data["receipts"].append(dict(**tag,test=name,panel=panel,draw=d,kind=q,
                   time=point["elapsed"],prior=r["initial"],pre=r["pre"],after=r["after"],
                   rows=r["trial"],votes=r["votes"],source=digest(file)))
        key="repeat" if name=="screen" else name
        ds=run.choices(arrived,w,fit,key)
        for r,o in zip(arrived[192:],ds[192:],strict=True):
            who=dict(**tag,test=name,panel=r["panel"],j=r["j"],draw=r["draw"],kind=r["kind"])
            if name=="new":
                data["answers"].extend(dict(**who,mode=m,**z) for m,z in r["answers"].items())
                data["evidence"].append(dict(**who,**{k:z for k,z in r.items() if k not in
                          ("answers","trace","panel","j","draw","kind")},
                          **dict(zip(prior.LEVELS,r["trace"],strict=True))))
            for rule in (("choose",*task.EXTRA) if key=="repeat" else task.RULES):
                decision=prior.outcomes(r,rule,o[rule])
                data["trials"].append(dict(**who,**decision,current=o[rule]))
        if len(arrived)==384:
            result=task.result(arrived,ds)
            data["totals"].extend(dict(**tag,test=name,**r) for r in result["totals"] if r["held"])
            data["comparison"].append(dict(**tag,test=name,**result["timing"],rows=signature(arrived)))
    if all(len(t)==384 for t in panels.values()) and (p/"result.json").is_file():
        result=get(p/"result.json")
        assert result==run.report_all(p,panels,s,w)
        if tag["replayed"]:
            assert get(p/"restart.json")==run.proof(p)
        data["outcomes"].append(dict(**tag,passed=result["passed"],receipt=digest(p/"result.json")))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for k in parent.COURSES:
        for i in (1,2,3):
            for a in first.ACTORS:
                part(data,h,a,i,k,lambda path:report.read(path.relative_to(h)))
    for k,rows in data.items():
        for j in range(0,len(rows),1750):
            name="storyglassr_"+k+"_%02d.csv"%(j//1750+1)
            report.output(name,rows[j:j+1750])
            assert (report.HERE/"metrics"/name).stat().st_size<920000
    print("STORYGLASSR",len(data["settings"]),len(data["receipts"]),len(data["outcomes"]))


if __name__=="__main__":
    emit()

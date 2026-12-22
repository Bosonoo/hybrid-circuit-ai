"""STORYGLASS. Recover per-episode alternatives from receipts, without the manuscript text."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import storyglass_run as run
from storyglass_run import parent,task,digest,signature,cell


def score(t,h,a,i,k,get):
    p=run.home(h,a,i,k)
    if not (p/"settings.json").is_file():
        return
    info=get(p/"settings.json")
    expected=run.config(h,a,i,k,get)
    assert info["torch"].split("+")[0]==expected["torch"].split("+")[0]
    assert info==dict(expected,torch=info["torch"])
    setup=digest(p/"settings.json")
    again=(p/"restart.json").is_file()
    tag=dict(writer=a,seed=i,course=k,restored=int(again))
    w=None
    stamp=""
    rows=[]
    for pos,order in enumerate(run.ORDERS):
        if pos==16 and (p/"fit.json").is_file():
            f=get(p/"fit.json")
            w=run.fit(rows,i)
            assert f==dict(fit=w,source=signature(rows),seal=setup)
            stamp=digest(p/"fit.json")
            for name in cell.TRAIN:
                t["coefficients"].append(dict(**tag,contact=name,width=len(w[name]),fit=stamp,
                   **{"w%02d"%j:x for j,x in enumerate(w[name]+[0.]*(16-len(w[name])))}))
        path=run.shot(p,order)
        if not path.is_file():
            break
        panel,d,q=order
        assert (w is None)==(pos<16)
        source=parent.item(parent.folder(h,a,i,k),panel,d)
        ref=get(source)
        assert digest(source.with_suffix(".private"))==ref["proof"]
        spec=run.describe(order,setup,digest(source),stamp)
        part=run.verify_part(path,spec,get)
        rows.extend(part["examples"])
        t["receipts"].append(dict(**tag,panel=panel,draw=d,kind=q,setup=setup,source=spec["source"],
             state=part["initial"],before=part["pre"],after=part["after"],frames=part["screens"],
             seconds=get(path)["elapsed"],answer=part["trial"],seal=digest(path)))
    done=(p/"result.json").is_file()
    # A finishing process may add a result after the last partial file check.
    done=done and len(rows)==384
    assert not again or done
    t["settings"].append(dict(**tag,complete=int(done),rows=len(rows),setup=setup,
        config=signature(info["code"]),revision=info["lock"],source=info["papers"],
        parent=info["writer"],contact=info["local"],trained=info["projection"],
        ridge=info["ridge"],cost=info["cost"],split=info["rng"],gain=info["charge"],
        framework=info["torch"],numeric=info["numpy"]))
    votes=run.votes(rows,w) if w else None
    for idx,r in enumerate(rows):
        group=dict(**tag,panel=r["panel"],draw=r["draw"],question=r["kind"],j=r["j"])
        t["evidence"].append(dict(**group,**{z:y for z,y in r.items() if z not in
          ("answers","trace","kind","j","panel","draw")},**dict(zip(task.LEVELS,r["trace"],strict=True))))
        for name in task.VIEWS:
            t["answers"].append(dict(**group,method=name,**r["answers"][name]))
        if votes is not None:
            for name in task.RULES:
                level=votes[idx][name]
                t["choices"].append(dict(**group,level=level,**task.outcomes(r,name,level)))
    if done:
        result=get(p/"result.json")
        assert result==run.finish(p,rows,w)
        if again:
            assert get(p/"restart.json")==run.proof(p)
        t["summary"].extend(dict(**tag,**x) for x in result["totals"])
        t["paired"].append(dict(**tag,**result["timing"],records=result["table"],
                         result=digest(p/"result.json")))


def emit():
    h=report.DATA
    t=defaultdict(list)
    for a in run.ACTORS:
        for i in (1,2,3):
            for k in parent.COURSES:
                score(t,h,a,i,k,lambda path:report.read(path.relative_to(h)))
    for label,values in t.items():
        for j in range(0,len(values),1100):
            name="storyglass_%s_%02d.csv"%(label,1+j//1100)
            report.output(name,values[j:j+1100])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("STORYGLASS",len(t["settings"]),len(t["evidence"]),len(t["paired"]))


if __name__=="__main__":
    emit()

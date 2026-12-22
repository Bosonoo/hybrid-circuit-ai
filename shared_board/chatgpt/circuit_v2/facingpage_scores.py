"""Recalculate the recall and page-swap contrasts. Publish no text, contact inputs or weights."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import facingpage_run as run
from facingpage_run import signature,digest,ORDER,task,PARENTS


def parts(h,a,i,get,data):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==run.config(h,a,i,get)
    seal=digest(p/"settings.json")
    replay=(p/"restart.json").is_file()
    done=(p/"result.json").is_file()
    assert not replay or done
    key=dict(writer=a,seed=i,completed=int(done),repeated=int(replay))
    data["settings"].append(dict(**key,seal=seal,source=cfg["source"],setup=cfg["setup"],census=cfg["census"],
        tickets=cfg["tickets"],order=cfg["order"],lock=cfg["lock"],code=signature(cfg["code"]),
        settings=signature(cfg["settings"]),training=cfg["training"],software=cfg["software"],numpy=cfg["numpy"]))
    if not (p/"contact.json").exists():
        return
    result=get(p/"contact.json")
    fit=result["fit"]
    assert result["setup"]==seal and len(fit["trace"])==run.cell.STEPS
    assert len(fit["learned"])==len(fit["scramble"])==run.cell.FEATURES
    assert sum(r["used"] for r in fit["counts"])==fit["rows"]
    learned=digest(p/"contact.json")
    data["practice"].extend(dict(**key,positions=fit["places"],source=learned,**u) for u in fit["counts"])
    data["steps"].extend(dict(**key,**u) for u in fit["trace"])
    samples=[]
    rows=[]
    choice=""
    for order in ORDER:
        panel,d,k=order
        if not (run.destination(p,order)).is_file():
            assert not done
            return
        if panel in task.HELD and not choice:
            z=get(p/"choice.json")
            assert (z["seal"],z["read"],z["n"],z["source"])==(seal,learned,len(samples),signature(samples))
            weights=run.cell.learn_gate(samples,task.SEED+i)
            assert weights==z["weights"]
            assert z["won"]==sum(x["gain"]>0 for x in samples)
            assert z["lost"]==sum(x["gain"]<0 for x in samples)
            choice=digest(p/"choice.json")
            data["choice"].append(dict(**key,origin=choice,source=z["source"],n=z["n"],won=z["won"],lost=z["lost"]))
        rec=run.verify(p,order,seal,learned,choice,get)
        path=run.destination(p,order)
        raw=get(path)
        tag=dict(**key,panel=panel,draw=d,kind=k)
        data["receipts"].append(dict(**tag,source=digest(path),elapsed=raw["elapsed"],result=raw["proof"],
             order=signature(raw["sequence"]),state=signature(rec["proof"]),outputs=rec["outputs"]))
        samples.extend(rec["examples"])
        rows.extend(rec["rows"])
        for b in rec["panes"]:
            data["views"].append(dict(**tag,origin=b["draw"],slot=b["j"],source=b["kind"],
                **{n:u for n,u in b.items() if n not in ("draw","j","kind")}))
        for t in rec["examples"]:
            data["lessons"].append(dict(**tag,slot=t["j"],population=signature(t["pre"]),change=t["gain"]))
        for z in rec["rows"]:
            u=z["row"]
            data["histories"].append(dict(**key,**u))
            for name,point in z["contact"].items():
                data["signal"].append(dict(**tag,j=u["j"],mode=name,**point))
            for name,out in z["scores"].items():
                data["answers"].append(dict(**tag,j=u["j"],mode=name,eligible=u["eligible"],**out))
    if done:
        final=get(p/"result.json")
        assert final==run.finish(p,rows)
        if replay:
            assert get(p/"restart.json")==run.receipt(p)
        data["summary"].extend(dict(**key,**r) for r in final["totals"])
        data["decision"].extend(dict(**key,result=digest(p/"result.json"),**r) for r in final["decision"])
        data["pairs"].extend(dict(**key,**r) for r in task.joined(rows))


def emit():
    assert not sys.flags.optimize
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            parts(h,a,i,lambda p:report.read(p.relative_to(h)),data)
    for kind,values in data.items():
        for start in range(0,len(values),1200):
            title="facingpage_"+kind+"_%02d.csv"%(start//1200+1)
            report.output(title,values[start:start+1200])
            assert (report.HERE/"metrics"/title).stat().st_size<950000
    print("FACINGPAGE",len(data["settings"]),len(data["histories"]),len(data["decision"]))


if __name__=="__main__":
    emit()

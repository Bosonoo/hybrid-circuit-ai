"""LIVEINKR. Export counts, held tests and fit receipts only."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import liveinkr_run as run
import liveinkr_draft as desk
from liveinkr_run import ARMS,digest


def add(data,h,i,k,get):
    p=run.folder(h,i,k)
    if not (p/"settings.json").exists():
        return
    info=get(p/"settings.json")
    config=run.config(h,i,k,get)
    assert config["torch"].split("+")[0]==info["torch"].split("+")[0]
    assert info==dict(config,torch=info["torch"])
    ready=(p/"restart.json").is_file()
    head=digest(p/"settings.json")
    tag=dict(seed=i,reader=k,settings=head,verified=int(ready))
    data["settings"].append(dict(**tag,prior=info["prior"],calibration=info["control"],
       eye=info["display"],course=info["lock"],steps=info["steps"],salt=info["salt"],
       cap=info["cap"],words=info["window"],lr=info["rate"],batch=info["batch"]))
    for a in ARMS:
        f=p/(a+".json")
        if not f.is_file():
            return
        o=get(f)
        assert o["config"]==head and o["arm"]==a
        if a!="frozen":
            assert digest(p/(a+".pt"))==o["model"]
        data["fits"].append(dict(**tag,arm=a,**o["size"],**o["eligible"],fit=digest(f),
           model=o["model"],seconds=o["seconds"]))
        data["training"].extend(dict(**tag,arm=a,**t) for t in o["history"])
    if not (p/"result.json").is_file():
        return
    obj=get(p/"result.json")
    proof=run.verify(p,obj)
    if ready:
        assert proof==get(p/"restart.json")
    data["comparison"].append(dict(**tag,result=proof["result"],**obj["decision"]))
    data["panels"].extend(dict(**tag,**r) for r in obj["totals"])
    # Every bit is an outcome, a read or a behaviour label. No targets or predictions.
    for arm,panels in obj["events"].items():
        for name,rows in panels.items():
            for stage,flags in rows.items():
                for flag,code in flags.items():
                    data["indicators"].append(dict(**tag,arm=arm,panel=name,state=stage,flag=flag,
                       packed=code))


def transfer(data,h,a,i,get):
    p=desk.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    setup=get(p/"settings.json")
    assert setup==dict(desk.config(h,a,i,get),torch=setup["torch"])
    tag=dict(actor=a,seed=i,setup=digest(p/"settings.json"),restored=int((p/"restart.json").is_file()))
    data["probes"].append(dict(**tag,prior=setup["original"],study=setup["history"]))
    if not (p/"result.json").is_file():
        return
    earlier=get(desk.previous.folder(h,a,i)/"result.json")
    r=get(p/"result.json")
    assert r["config"]==tag["setup"] and r["results"]==desk.evaluate(r["items"],earlier)
    proof=digest(p/"result.json")
    if tag["restored"]:
        assert get(p/"restart.json")==dict(result=proof,total=512*len(desk.METHODS))
    for method,s in r["results"].items():
        data["on_draft"].append(dict(**tag,method=method,**s["bridge"],**s["contrast"],result=proof))
        for k in ("summary","histories"):
            data["draft_"+k].extend(dict(**tag,method=method,**row) for row in s[k])
        data["draft_items"].extend(dict(**tag,method=method,**row) for row in r["items"][method])


def emit():
    data=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for k in run.task.ACTORS:
            add(data,h,i,k,lambda path:report.read(path.relative_to(h)))
        for a in desk.task.c.ACTORS:
            transfer(data,h,a,i,lambda path:report.read(path.relative_to(h)))
    for k,rows in data.items():
        for j in range(0,len(rows),1350):
            name="liveinkr_"+k+"_%02d.csv"%(j//1350+1)
            report.output(name,rows[j:j+1350])
            assert (report.HERE/"metrics"/name).stat().st_size<900000
    print("LIVEINKR",len(data["settings"]),len(data["comparison"]),len(data["panels"]))


if __name__=="__main__":
    emit()

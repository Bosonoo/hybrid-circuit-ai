"""WORDCURRENT. Recount every error and match the ordinary and altered requests."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrent_run as run
from wordcurrent_run import task,digest
import report


def inspect(data,h,i,k,get):
    p=run.folder(h,i,k)
    if not (p/"settings.json").exists():
        return
    c=get(p/"settings.json")
    assert c==dict(run.config(h,i,k,get),torch=c["torch"])
    repeat=(p/"restart.json").exists()
    tag=dict(reader=k,seed=i,replay=int(repeat),config=digest(p/"settings.json"))
    data["settings"].append(dict(**tag,lock=c["lock"],source=c["source"],
      words=c["words"],steps=c["steps"],batch=c["batch"],rate=c["rate"],clip=c["clip"],salt=c["salt"]))
    for a,f in run.inspect(p,get).items():
        data["fits"].append(dict(**tag,arm=a,fit=digest(p/(a+".json")),
             seconds=f["seconds"],model=f["model"],**f["stats"]))
        for step in f["trace"]:
            data["training"].append(dict(**tag,arm=a,**step))
    if not (p/"result.json").is_file():
        return
    obj=get(p/"result.json")
    # The sealed fitter wrote the summary list in the declared order.
    assert set(obj["events"])==set(task.PROTOCOL)
    ordered=dict(obj,events={u:obj["events"][u] for u in task.PROTOCOL})
    assert ordered==obj
    receipt=run.verify(p,ordered)
    if repeat:
        assert get(p/"restart.json")==receipt
    data["decision"].append(dict(**tag,result=receipt["result"],**obj["decision"]))
    data["summary"].extend(dict(**tag,**t) for t in obj["totals"])
    for actor,panels in obj["events"].items():
        for panel,cases in panels.items():
            for variant,z in cases.items():
                for key,value in sorted(z["mask"].items()):
                    data["masks"].append(dict(**tag,arm=actor,panel=panel,intervention=variant,
                         before=z["intro"],state=z["state"],column=key,packed=value))


def emit():
    data=defaultdict(list)
    h=report.DATA
    assert task.design()==run.LOCK
    for i in (1,2,3):
        for k in task.case.ACTORS:
            inspect(data,h,i,k,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),1000):
            file="wordcurrent_"+key+"_%02d.csv"%(j//1000+1)
            report.output(file,rows[j:j+1000])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("WORDCURRENT",len(data["fits"]),len(data["summary"]),len(data["decision"]))


if __name__=="__main__":
    emit()

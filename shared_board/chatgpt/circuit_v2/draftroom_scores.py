"""DRAFTROOM. Rebuild all explicit choices and controls, leaving raw images private."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import draftroom_run as run
from draftroom_run import cases,signature,sha


def parts(data,h,i,get):
    p=run.folder(h,i)
    if not (p/"settings.json").exists():
        return
    setup=get(p/"settings.json")
    assert setup==run.config(h,i,get)
    done=(p/"result.json").exists()
    replay=(p/"restart.json").exists()
    assert not replay or done
    origin=dict(seed=i,finished_record=int(done),replayed=int(replay),settings=sha(p/"settings.json"),
          questions=setup["questions"],code=signature(setup["code"]),old_overlap=sum(setup["overlap"]),
          alphabet=setup["alphabet"],threshold=setup["threshold"],extra_steps=setup["steps"])
    for phase in ("first","again"):
        loc=p/(phase+".json")
        if loc.exists():
            timing=get(loc)
            assert timing["digest"]==sha(p/"result.json")
            origin[phase]=timing["seconds"]
    data["settings"].append(origin)
    if not done:
        return
    doc=get(p/"result.json")
    assert doc["settings"]==origin["settings"] and doc["decisions"]==run.result(doc["tables"])
    if replay:
        assert get(p/"restart.json")==run.receipt(p,doc)
    assert len(doc["decisions"])==len(run.ARMS)
    for r,k in run.ARMS:
        which=r+"_"+k
        tag=dict(seed=i,condition=r,kind=k,replayed=int(replay))
        z=doc["decisions"][which]
        fields={q:v for q,v in z.items() if q!="totals"}
        assert all(isinstance(v,int) for v in fields.values())
        data["parents"].append(dict(**tag,receipt=sha(p/"result.json"),**setup["parents"][which],
                        evidence=signature(doc["proof"]),**fields))
        for row in z["totals"]:
            panel,view=row["panel"],row["view"]
            seq=doc["tables"][which][panel][view]
            data["summary"].append(dict(**tag,**row))
            data["trials"].extend(dict(**tag,panel=panel,view=view,**z) for z in seq)


def emit():
    h=report.DATA
    data=defaultdict(list)
    assert not sys.flags.optimize
    for i in (1,2,3):
        parts(data,h,i,lambda p:report.read(p.relative_to(h)))
    for kind,values in data.items():
        for j in range(0,len(values),1200):
            name="draftroom_"+kind+"_%02d.csv"%(j//1200+1)
            report.output(name,values[j:j+1200])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("DRAFTROOM",len(data["parents"]),len(data["trials"]),sum(r["replayed"] for r in data["parents"]))


if __name__=="__main__":
    emit()

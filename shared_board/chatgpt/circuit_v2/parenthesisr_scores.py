"""Settings, learning history, decisions, replay and numeric trials for PARENTHESISR."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_run as run
from parenthesisr_run import task,digest
import report


def measurements(data,h,i,k,get):
    p=run.folder(h,i,k)
    info=p/"settings.json"
    if not info.is_file():
        return
    settings=get(info)
    assert settings==dict(run.config(h,i,k,get),software=settings["software"])
    replay=(p/"restart.json").is_file()
    done=(p/"result.json").is_file()
    assert not replay or done
    tag=dict(reader=k,seed=i,replayed=int(replay),finished_record=int(done))
    data["settings"].append(dict(**tag,setup=digest(info),**{q:v for q,v in settings.items()
           if q not in ("reader","seed","code","arms","order","panels","software")},
           torch=settings["software"][0],numpy=settings["software"][1],
           files=hashlib.sha256(json.dumps(settings["code"],sort_keys=True).encode()).hexdigest()))
    models={}
    for arm in task.ARMS:
        path=p/(arm+".json")
        if not path.exists():
            assert not done
            continue
        fit=get(path)
        assert fit["config"]==digest(info) and fit["arm"]==arm
        assert fit["model"]==(settings["model"] if arm=="frozen" else digest(path.with_suffix(".pt")))
        models[arm]=digest(path)
        data["fit"].append(dict(**tag,fit=models[arm],**{z:v for z,v in fit.items() if z!="trace"}))
        data["steps"].extend(dict(**tag,arm=arm,**r) for r in fit["trace"])
    if not done:
        return
    result=get(p/"result.json")
    assert models==result["fit"]
    proof=run.verify(p,result)
    if replay:
        assert get(p/"restart.json")==proof
    for kind in ("first","again"):
        path=p/(kind+".json")
        if path.is_file():
            phase=get(path)
            assert phase==dict(**proof,seconds=phase["seconds"]) and phase["seconds"]>0
            data["timing"].append(dict(**tag,test=kind,seconds=phase["seconds"],receipt=digest(path)))
    data["decision"].extend(dict(**tag,source=proof["source"],**z) for z in result["decision"])
    for a in task.REPORT:
        for group,rows in result["outputs"][a].items():
            data[group].extend(dict(**tag,arm=a,**r) for r in rows)


def emit():
    h=report.DATA
    data=defaultdict(list)
    assert task.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for k in task.case.ACTORS:
            measurements(data,h,i,k,lambda path:report.read(path.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),2200):
            name="parenthesisr_"+key+"_%02d.csv"%(j//2200+1)
            report.output(name,rows[j:j+2200])
            assert (report.HERE/"metrics"/name).stat().st_size<920000
    print("PARENTHESISR",len(data["settings"]),len(data["fit"]),len(data["decision"]),len(data["cases"]))


if __name__=="__main__":
    emit()

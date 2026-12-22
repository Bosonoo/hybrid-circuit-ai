"""Public numerical evidence for BREAKOVER with no spellings or saved states."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import breakover_run as run
from breakover_run import task,digest


def part(h,i,k,get,data):
    p=run.folder(h,i,k)
    settings=p/"settings.json"
    if not settings.exists():
        return
    c=get(settings)
    assert c==dict(run.config(h,i,k,get),software=c["software"])
    end=p/"result.json"
    repeat=(p/"restart.json").exists()
    tag=dict(reader=k,seed=i,replayed=int(repeat),finished_record=int(end.exists()))
    data["settings"].append(dict(**tag,settings=digest(settings),parent=c["source"],source=c["input"],
                        lock=c["lock"],tolerance=c["tolerance"]))
    if not end.exists():
        assert not repeat
        return
    z=get(end)
    record=run.verify(p,z)
    if repeat:
        assert get(p/"restart.json")==record
    for mode in ("first","again"):
        path=p/(mode+".json")
        if path.exists():
            r=get(path)
            assert r==dict(**record,seconds=r["seconds"]) and r["seconds"]>0
            data["timing"].append(dict(**tag,phase=mode,seconds=r["seconds"],receipt=digest(path)))
    data["decision"].extend(dict(**tag,**record,**s) for s in z["decision"])
    for group,rows in z["data"].items():
        data[group].extend(dict(**tag,**item) for item in rows)


def emit():
    h=report.DATA
    data=defaultdict(list)
    first=h/"v2breakoverrich1"/"settings.json"
    if first.is_file():
        x=report.read(first.relative_to(h))
        assert x["lock"]==run.LOCK and x["seed"]==1 and x["reader"]=="rich"
        assert not (first.parent/"result.json").exists()
        data["stopped"].append(dict(reader="rich",seed=1,reason="state_type",scored=0,
              settings=digest(first),cell=x["code"]["breakover_cell"],runner=x["code"]["breakover_run"]))
    assert task.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for k in task.source.case.ACTORS:
            part(h,i,k,lambda p:report.read(p.relative_to(h)),data)
    for key,rows in data.items():
        for j in range(0,len(rows),1600):
            path="breakover_"+key+"_%02d.csv"%(j//1600+1)
            report.output(path,rows[j:j+1600])
            assert (report.HERE/"metrics"/path).stat().st_size<920000
    print("BREAKOVER",len(data["settings"]),len(data["decision"]),len(data["items"]))


if __name__=="__main__":
    emit()

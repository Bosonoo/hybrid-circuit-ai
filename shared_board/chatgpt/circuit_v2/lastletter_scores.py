"""Public numerical evidence for LASTLETTER with no spellings or saved states."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import lastletter_run as run
from lastletter_run import cell,prior,digest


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
    data["settings"].append(dict(**tag,settings=digest(settings),parent=c["prior"],source=c["base"],
                        lock=c["lock"],cost=c["cost"],salt=c["salt"]))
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
    data["decision"].append(dict(**tag,**record,**z["decision"]))
    for group,rows in z["data"].items():
        data[group].extend(dict(**tag,**item) for item in rows)


def emit():
    h=report.DATA
    data=defaultdict(list)
    assert cell.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for k in prior.task.case.ACTORS:
            part(h,i,k,lambda p:report.read(p.relative_to(h)),data)
    for key,rows in data.items():
        for j in range(0,len(rows),2400):
            path="lastletter_"+key+"_%02d.csv"%(j//2400+1)
            report.output(path,rows[j:j+2400])
            assert (report.HERE/"metrics"/path).stat().st_size<920000
    print("LASTLETTER",len(data["settings"]),len(data["decision"]),len(data["details"]))


if __name__=="__main__":
    emit()

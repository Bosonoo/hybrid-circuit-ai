"""Public numerical evidence for LASTLETTERR with no spellings or saved states."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import lastletterr_run as run
from lastletterr_run import cell,digest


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
    if (p/"fit.json").is_file():
        f=get(p/"fit.json")
        assert f["setup"]==digest(settings) and set(f["weights"])==set(cell.LEARN)
        data["fit"].append(dict(**tag,fit=digest(p/"fit.json"),**{a:b for a,b in f.items() if a!="weights"}))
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
    earlier=h/"v2lastletterrrich1"/"settings.json"
    if earlier.is_file():
        x=report.read(earlier.relative_to(h))
        assert x["lock"]==run.LOCK and x["seed"]==1 and x["reader"]=="rich"
        assert not (earlier.parent/"fit.json").exists()
        data["stopped"].append(dict(reader="rich",seed=1,reason="duplicate_weight_field",scored=0,
             settings=digest(earlier),cell=x["code"]["lastletterr_cell"],runner=x["code"]["lastletterr_run"]))
    assert cell.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for k in cell.old.case.ACTORS:
            part(h,i,k,lambda p:report.read(p.relative_to(h)),data)
    for key,rows in data.items():
        for j in range(0,len(rows),2400):
            path="lastletterr_"+key+"_%02d.csv"%(j//2400+1)
            report.output(path,rows[j:j+2400])
            assert (report.HERE/"metrics"/path).stat().st_size<920000
    print("LASTLETTERR",len(data["settings"]),len(data["decision"]),len(data["evidence"]))


if __name__=="__main__":
    emit()

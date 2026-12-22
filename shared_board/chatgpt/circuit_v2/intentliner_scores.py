"""INTENTLINER. Validate trials and paired gains, exporting no requests or generated words."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import intentliner_run as run
import report
from intentliner_run import cases,LEVELS,PANELS,digest,signature,N


def trials(data,p,h,get,a,i):
    identity=dict(writer=a,seed=i)
    for q in sorted(p.glob("*/begin.json")):
        z=get(q)
        stage=q.parent
        phase,attempt=z["phase"],z["attempt"]
        assert stage.name==phase+str(attempt) and phase in ("smoke","all","repeat")
        assert z==dict(seed=i,actor=a,phase=phase,attempt=attempt,design=run.LOCK,
           run=digest(Path(run.__file__)),course=digest(Path(cases.__file__)))
        record=dict(**identity,stage=phase,attempt=attempt,begin=digest(q))
        paths=[stage/(kind+".json") for kind in ("finished","stopped") if (stage/(kind+".json")).exists()]
        if not paths:
            data["attempts"].append(dict(**record,status="pending"))
            continue
        file,=paths
        end=get(file)
        assert end["start"]==digest(q)
        record.update(status=file.stem,seconds=end["seconds"],proof=digest(file))
        check=stage/"samples.jsonl"
        if check.exists():
            samples=report.read(check.relative_to(h),lines=True)
            record.update(samples=len(samples),measurements=digest(check))
            if samples:
                record.update(maximum_celsius=max(r["celsius"] for r in samples),
                              minimum_disk_mib=min(r["disk"] for r in samples))
        if file.stem=="finished":
            assert end["readings"]==digest(check)
            assert end["trial"]==digest(p/("fresh_ordinary.json" if phase=="smoke" else "result.json"))
            record.update(calls=end["calls"],cooling=end["cooling"],trial=end["trial"])
        else:
            assert end["reason"].isidentifier()
            record.update(reason=end["reason"])
        data["attempts"].append(record)


def part(data,h,a,i,get):
    p=run.folder(h,a,i)
    if not p.is_dir():
        return
    trials(data,p,h,get,a,i)
    if not (p/"settings.json").exists():
        return
    c=get(p/"settings.json")
    assert c==dict(run.setup(h,a,i,get),software=c["software"])
    replay=(p/"restart.json").exists()
    done=(p/"result.json").exists()
    tag=dict(writer=a,seed=i,complete=int(done),replayed=int(replay))
    assert not replay or done
    data["settings"].append(dict(**tag,setup=digest(p/"settings.json"),parent=c["old"],
        source=c["proven"],weights=signature(c["weights"]),files=signature(c["code"]),
        params=c["size"],lock=c["lock"],randomness=signature(c["draws"]),limit=c["limit"],
        temperature=c["temp"],offset=c["offset"],salt=c["salt"],course=c["course"],engine=c["engine"]))
    events={}
    for panel in PANELS:
        event={}
        for level in cases.levels(a):
            path=p/(panel+"_"+level+".json")
            if not path.exists() and not done:
                continue
            shots=run.read_panel(p,panel,level,get)
            event[level]=shots
            assert len(shots)==2 and shots[0]["initial"]==shots[1]["initial"]
            for d,x in enumerate(shots):
                head=dict(**tag,panel=panel,level=level,draw=d)
                assert len(x["marks"])==N
                data["draws"].append(dict(**head,changed=x["changed"],start=x["initial"],end=x["final"],body=x["transcript"],
                    request=x["request"],count=x["count"],receipt=digest(path)))
                for j,r in enumerate(x["marks"]):
                    score=event["ordinary"][d]["marks"][j]
                    data["detail"].append(dict(**head,case=j,**r,output=x["individual"][j],
                       gain=int(r["success"]>score["success"]),loss=int(r["success"]<score["success"])))
        events[panel]=event
        assert len({x["request"] for v in event.values() for x in v})<=1
    if not done:
        return
    obj=get(p/"result.json")
    expected=dict(setup=digest(p/"settings.json"),events=signature(events),**cases.summarize(events,a))
    assert expected==obj
    proof=digest(p/"result.json")
    if replay:
        assert get(p/"restart.json")==dict(source=proof,exact=len(PANELS)*len(cases.levels(a))*2*N)
    for key,value in obj["decision"].items():
        data["decision"].append(dict(**tag,receipt=proof,test=key,value=value))
    data["totals"].extend(dict(**tag,**z) for z in obj["totals"])


def emit():
    h=report.DATA
    data=defaultdict(list)
    assert cases.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for a in run.old.PARENTS:
            part(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),1250):
            file="intentliner_"+key+"_%02d.csv"%(1+j//1250)
            report.output(file,rows[j:j+1250])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("INTENTLINER",len(data["attempts"]),len(data["detail"]),len(data["decision"]))


if __name__=="__main__":
    emit()

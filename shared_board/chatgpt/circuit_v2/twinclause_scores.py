"""TWINCLAUSE. Check both orders and all trials, exporting no requests or generated words."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinclause_run as run
import report
from twinclause_run import cases,LEVELS,PANELS,digest,signature,N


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
            assert end["trial"]==digest(p/("and_story0_ordinary.json" if phase=="smoke" else "result.json"))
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
    tag=dict(writer=a,seed=i,finished_record=int(done),replayed=int(replay))
    assert not replay or done
    data["settings"].append(dict(**tag,setup=digest(p/"settings.json"),parent=c["old"],
        source=c["proven"],weights=signature(c["weights"]),files=signature(c["code"]),
        params=c["size"],lock=c["lock"],randomness=signature(c["draws"]),limit=c["limit"],short=c["short"],
        temperature=c["temp"],offset=c["offset"],salt=c["salt"],course=c["course"],engine=c["engine"]))
    events={}
    for panel in PANELS:
        key=cases.title(panel)
        events[key]={}
        for level in cases.arms(a):
            path=p/(key+"_"+level+".json")
            if not path.exists() and not done:
                continue
            shots=run.read_panel(p,panel,level,get)
            events[key][level]=shots
            assert shots[0]["initial"]==shots[1]["initial"]
            for d,x in enumerate(shots):
                head=dict(**tag,panel=key,level=level,draw=d)
                data["draws"].append(dict(**head,**{k:v for k,v in x.items() if k not in ("marks","draw")},
                    receipt=digest(path)))
                data["detail"].extend(dict(**head,case=j,**r) for j,r in enumerate(x["marks"]))
                if level=="ordinary" and panel[1] in ("job","item"):
                    import re
                    raw=run.read(p/(key+"_ordinary.private"))[d]
                    assert signature(raw)==x["transcript"]
                    for j,(sample,mark) in enumerate(zip(raw,x["marks"],strict=True)):
                        text=sample["text"].strip()
                        tokens=re.findall("[a-z]+",text.lower())
                        w=cases.facts(j)[int(panel[1]=="item")]
                        other=cases.facts(j)[int(panel[1]=="job")]
                        data["format"].append(dict(**head,case=j,kind=panel[1],reply=mark["reply"],
                            success=mark["success"],fold=int(text.casefold()==w),only=int(tokens==[w]),
                            contains=int(w in tokens),other=int(other in tokens),ended=mark["stop"],
                            single=int(len(tokens)==1),blank=int(not tokens)))
    if not done:
        return
    obj,paired=run.result(p,a,events)
    assert get(p/"result.json")==obj
    if replay:
        assert get(p/"restart.json")==run.proof(p,a)
    data["decision"].append(dict(**tag,receipt=digest(p/"result.json"),**obj["decision"]))
    data["pairs"].extend(dict(**tag,**v) for v in paired)
    for key in ("totals","paired","complete"):
        data[key].extend(dict(**tag,**z) for z in obj[key])


def emit():
    h=report.DATA
    data=defaultdict(list)
    assert cases.lock()==run.LOCK and not sys.flags.optimize
    for i in (1,2,3):
        for a in run.old.PARENTS:
            part(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for key,rows in data.items():
        for j in range(0,len(rows),930):
            file="twinclause_"+key+"_%02d.csv"%(1+j//930)
            report.output(file,rows[j:j+930])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("TWINCLAUSE",len(data["attempts"]),len(data["detail"]),len(data["decision"]))


if __name__=="__main__":
    emit()

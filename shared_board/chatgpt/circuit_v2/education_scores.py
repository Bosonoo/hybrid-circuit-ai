"""WORLDSCHOOL / BLUELEAF evidence. Verify both generation orders before giving credit."""
from pathlib import Path
import sys
import math
import json
import hashlib
import statistics
from collections import defaultdict,Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import worldschool_read as r
import blueleaf_read as e
from worldschool_train import b,w,np
from blueleaf_train import data as d
from test_education_public import paired

HOME=report.DATA.resolve()


def sha(p):
    return report.FILES[Path(p).as_posix()]


def read(p):
    return report.read(p)


def has(p):
    return (HOME/p).is_file()


def indexed(path):
    r=read(path)
    return r,sha(path)


def papers(t,key,exam,repeat):
    a,h=indexed(exam)
    t["cuts"].append(dict(**key,label="ordinary" if exam.name.startswith("ordinary")else "legacy",
                     status="replayed"if has(repeat)else "exam_only",evidence=h))
    if not has(repeat):return None
    q,g=indexed(repeat)
    assert a["proof"]==q["proof"]
    v=a["proof"]
    return v,dict(**key,first=h,again=g,writer=v["whole"],calls=v["calls"],proof=v["history"],
                  input=v["input"],source=v["file"],code=w.stamp(v.get("programs",v.get("method"))),
                  seconds=a["seconds"],repeat_seconds=q["seconds"],peak=max(a["heat"]+q["heat"]))


def old_sitting(t,root,i,a,n,writer):
    key=dict(seed=i,arm=a,step=n)
    head=root/f"eval{n}_exam.json"
    if not has(head):return
    match=papers(t,key,head,root/f"eval{n}_repeat.json")
    if not match:return
    v,marks=match
    assert writer==v["whole"]
    p=read(root/f"eval{n}_responses.json")
    assert sha(root/f"eval{n}_responses.json")==v["file"] and w.stamp(p)==v["history"]
    assert r.totals(p)==v["summary"]
    assert v["ref"]["seed"]==i and v["ref"]["n"]==n
    for k,x in v["method"].items():assert x==w.digest(Path(__file__).with_name(k+".py"))
    for panel,z in sorted(v["summary"].items()):
        t["panels"].append(dict(**key,panel=panel,**z))
    t["exams"].append(marks)
    for tag in sorted(p["items"],key=int):
        chunk=p["items"][tag]
        for j,row in enumerate(chunk["rows"]):
            cols={k:v for k,v in row.items()if k not in ("bits","first","receipt","story_hash")}
            t["items"].append(dict(**key,case=12*int(tag)+j,labels="v"+"".join(map(str,row["bits"])),
                                opening=row.get("first",-1),outcome=row["receipt"],**cols))
    for z in p["old"]:
        t["old"].append(dict(**key,**z))


def daily(t,root,i,a,n,writer):
    key=dict(seed=i,arm=a,step=n)
    path=root/f"ordinary{n}_exam.json"
    if not has(path):return
    match=papers(t,key,path,root/f"ordinary{n}_repeat.json")
    if not match:return
    v,marks=match
    assert writer==v["whole"]and v["deck"]==d.DECK
    log,h=indexed(root/f"ordinary{n}_answers.json")
    assert v["file"]==h and w.stamp(log)==v["history"]and e.totals(log)==v["summary"]
    t["shortexam"].append(marks)
    for name,c in sorted(v["summary"].items()):
        t["ordinary"].append(dict(**key,subject=name,**c))
    for k in range(16):
        for j,trial in enumerate(log[str(k)]["rows"]):
            assert trial["kind"]==d.cases.CATEGORIES[k//2]
            for z,q in enumerate(trial["marks"]):
                t["replies"].append(dict(**key,case=k*12+j,subject=trial["kind"],pair=trial["i"],
                    twin=trial["twin"],turn=z,last=int(z==trial["attempts"]-1),
                    declined=int(not q["length"]and not q["limit"]and not q["quiet"]),**q))


def quickstep(t):
    f=Path("v2worldschool")
    clock,original=indexed(f/"time12.json")
    timing,latest=indexed(f/"quickstep.json")
    assert latest==r.fit.QUICK and timing["temperatures"]and clock["state"]==28197
    assert timing["params"]==clock["params"]==w.AMOUNT
    for k,h in timing["programs"].items():
        assert h==w.digest(Path(__file__).with_name(k+".py"))
    p,q,z=timing["steps"]
    for j in range(3):
        for k in ("gradient","current","checkpoint"):
            assert p["ticks"][j][k]==q["ticks"][j][k]==z["ticks"][j][k]
        for arm,run in zip(("serial","accelerated","again"),(p,q,z)):
            t["timing"].append(dict(arm=arm,**run["ticks"][j],receipt=latest,peak=run["peak"],
                                    source=timing["parent"],width=timing["rows"],span=timing["span"]))
    for j,seconds in enumerate(clock["steps"]):
        t["reference"].append(dict(step=(1,2,3,2,3)[j],restored=int(j>=3),seconds=seconds,
                                 receipt=original,peak=clock["peak"],elapsed=clock["elapsed"],
                                 width=clock["rows"],span=clock["ticks"],proof=clock["updates"][(0,1,2,1,2)[j]]["checkpoint"]))


def courses(t,i):
    folder=Path(f"v2worldschool{i}")
    roots={}
    for a in b.ARMS:
        root=folder/a
        key=dict(seed=i,arm=a)
        v,h=indexed(root/"course.json")
        assert v["arm"]==a and v["seed"]==i
        labelled=read(root/"labels.json")
        assert b.seal(labelled["old"])==v["old"]
        for name,mark in v["data"].items():
            assert w.digest(HOME/root/name)==mark
        for k,unique in sorted(v["unique"].items()):
            n=len(labelled[k])
            assert n==1000 and len(set(s[0]for s in labelled[k]))==unique["pairs"]
            t["lessons"].append(dict(**key,domain=k,groups=n,**unique,course=h))
            for block,m in enumerate(v["blocks"]):
                active,labels=m[k]
                t["balance"].append(dict(**key,domain=k,block=block,active=active,labels=labels))
        t["courses"].append(dict(**key,active=v["active"],targets=v["labels"],first=v["first"],
                          old=v["old"],blocks=w.stamp(v["blocks"]),course=h,**{
                          "tokens":v["data"]["x.i16"],"teach":v["data"]["y.i16"],
                          "materials":w.stamp(v["materials"])}))
        roots[a]=v
        complete=has(root/"fit.json")
        meta=None
        weights={}
        for n in (100,300,1000):
            p=root/f"step{n}.json"
            if has(p):
                ref,k=indexed(p)
                assert w.digest(HOME/root/f"step{n}.pt")==ref["file"]
                t["checkpoints"].append(dict(**key,step=n,seal=k,**ref))
                weights[n]=ref
        for stage in ("pre","fit"):
            path=root/(stage+".json")
            if not has(path):continue
            f,h=indexed(path)
            spec=f["spec"]
            assert spec["course"]==w.stamp(v)and spec["parent"]==w.PARENTS[i-1] and spec["seed"]==i
            assert spec["arm"]==a and spec["size"]==w.AMOUNT and spec["active"]==w.CHANGE
            assert spec["model"]==w.stamp(w.code()) and spec["checks"]==r.fit.QUICK
            if meta is None:meta=spec
            assert meta==spec
            assert len(f["history"])==len(f["durations"])==f["end"]==(110 if stage=="pre"else 1000)
            t["training"].append(dict(**key,stage=stage,end=f["end"],offset=f["offset"],
                elapsed=f["elapsed"],seconds=sum(f["durations"]),median=statistics.median(f["durations"]),
                peak=f["peak"],temp=max(f["temperatures"]),resume=f["restored"],whole=f["combined"],
                parent=spec["parent"],core=spec["fixed"]if "fixed"in spec else spec["rest"],
                archived=h,config=w.stamp(spec),arm_code=w.stamp(spec["code"])))
            if stage=="pre":
                pre=f
            else:
                assert f["history"][:110]==pre["history"] and f["restored"]==10
                assert sum(row["active"]for row in f["history"])==v["active"]
                assert sum(row["label"]for row in f["history"])==v["labels"]
            if (stage=="pre")!=complete:
                for row,seconds in zip(f["history"],f["durations"]):
                    t["updates"].append(dict(**key,seconds=seconds,**row))
            for n,info in weights.items():
                if n<=f["end"]:
                    assert w.stamp(f["history"][:n])==info["history"]
                    assert info["spec"]==w.stamp(meta)
        if complete:
            for n in weights:
                path=root/f"eval{n}_exam.json"
                if not has(path):continue
                receipt=read(path)["proof"]
                assert receipt["ref"]["receipt"]==weights[n]["file"]
                if n==1000:assert receipt["whole"]==f["combined"]
                old_sitting(t,root,i,a,n,receipt["whole"])
    assert len({v["first"]for v in roots.values()})==2
    for col in ("old","blocks","labels","active"):
        assert len({w.stamp(q[col])for q in roots.values()})==1


def blue(t,i):
    home=Path(f"v2blueleaf{i}")
    if not has(home/"calibration.json"):return
    cal,h=indexed(home/"calibration.json")
    assert cal["seed"]==i and cal["reference"]==w.PARENTS[i-1] and cal["prior"]==r.fit.QUICK
    for name,v in sorted(cal["validation"].items()):
        t["stream"].append(dict(seed=i,kind=name,receipt=h,writer=cal["writer"],code=cal["program"],**v))
    old_sitting(t,Path(f"v2worldschool{i}")/"parent",i,"parent",0,cal["writer"])
    daily(t,home/"parent",i,"parent",0,cal["writer"])
    for split in d.FILES:
        loc=home/split
        if not has(loc/"start.json"):continue
        key=dict(seed=i,arm=split)
        initial,begin=indexed(loc/"start.json")
        q=initial["meta"]
        assert q["seed"]==i and q["file"]==split and q["parent"]==w.PARENTS[i-1]
        assert cal["writer"]==initial["writer"]or split=="chat"
        assert q["backing"]["entry"]==h
        source=q["backing"]["plan"]["summary"]
        t["origins"].append(dict(**key,start=begin,starting=initial["writer"],spec=w.stamp(q),
                       prior=q["previous"]or "none",parent=q["parent"],code=w.stamp(q["programs"]),
                       fixed=q["fixed"],amount=q["amount"],active=q["active"],state=q["values"],
                       inputs=source["active"],answers=source["labels"],visits=source["visits"],
                       windows=source["windows"],mixture=q["mix"],rate=q["rate"],final_rate=q["end_rate"]))
        def guided(j,n,v):
            t["guided"].append(dict(**key,step=j,window=n,elapsed=v["seconds"],**v["scores"]))
        guided(0,0,initial["dev"])
        prev=begin
        window=steps=labels=0
        points=[]
        for item in sorted((HOME/loc).glob("record*.json"),key=lambda p:int(p.stem[6:])):
            rec,seal=indexed(loc/item.name)
            n=rec["window"]
            file=HOME/loc/f"carry{n}.pt"
            assert w.digest(file)==rec["file"]
            assert rec["config"]==w.stamp(q)and rec["prior"]==prev and rec["start"]==window
            assert n==len(rec["history"])+window and int(item.stem[6:])==n
            for z in rec["history"]:
                steps+=int(z["labels"]>0)
                labels+=z["labels"]
                window+=1
                assert (z["step"],z["window"])==(steps,window)
            assert steps==rec["step"] and labels==rec["targets"]
            prev=seal
            status=int(bool(rec["eval"]))
            if status:guided(steps,n,rec["eval"])
            loss=[j["source"]for j in rec["history"]if j["labels"]]
            t["blocks"].append(dict(**key,window=n,step=steps,covered=rec["covered"],targets=labels,
                 active_eval=status,mean=sum(loss)/len(loss)if loss else 0.,file=rec["file"],peak=rec["peak"],
                 peak_temp=max(rec["heat"]),seconds=rec["seconds"],writer=rec["writer"],receipt=seal,
                 previous=rec["prior"],state=rec["proof"],params=rec["part"]))
            for j in range(0,len(rec["history"]),100):
                tick=rec["history"][j:j+100]
                active=[q for q in tick if q["labels"]]
                t["curve"].append(dict(**key,first=tick[0]["window"],last=tick[-1]["window"],step=tick[-1]["step"],
                    labels=sum(z["labels"]for z in tick),used=len(active),
                    rehearsal_labels=sum(z["old_labels"]for z in active),
                    peak_norm=max((z["norm"]for z in active),default=0.),seal=w.stamp(tick),
                    **{k:math.fsum(z[k] for z in active)/max(1,len(active)) for k in ("rate","loss","source","rehearsal")}))
            if status:points.append((steps,rec["writer"]))
        first=loc/"pre.json"
        replay=loc/"replayed.json"
        if has(first):
            a,f=indexed(first)
            rep="pending"
            if has(replay):
                diff,rep=indexed(replay)
                assert a==diff and f==rep
                assert [z["step"]for z in a["steps"]if z["labels"]]==list(range(101,111))
            t["restarts"].append(dict(**key,first=f,check=rep,start=a["from_window"],end=a["last"],history=w.stamp(a["steps"])))
        stop="pending"
        if has(loc/"done.json"):
            m,stop=indexed(loc/"done.json")
            assert m["step"]==steps and m["final"]==prev and m["windows"]==window==source["windows"]
            assert m["used"]==source["visits"] and m["targets"]==labels==source["labels"]
        t["progress"].append(dict(**key,windows=window,updates=steps,labels=labels,final=stop))
        for j,writer in points:
            old_sitting(t,loc,i,split,j,writer)
            daily(t,loc,i,split,j,writer)


def source(t):
    for split in d.FILES:
        p=Path("v2blueleaf")/f"{split}.json"
        if not has(p):continue
        rec,h=indexed(p)
        assert rec["release"]==d.src.REV and (rec["size"],rec["raw"])==d.src.FILES[split]
        assert rec["withheld"]==d.PROTECTED and rec["alphabet"]==b.ALPHABET
        for item,x in rec["programs"].items():
            assert w.digest(Path(__file__).with_name(item+".py"))==x
        t["sources"].append(dict(arm=split,receipt=h,bytes=rec["size"],raw=rec["raw"],
                   revision=rec["release"],scanned=rec["scanned"],chunks=rec["chunks"],seconds=rec["elapsed"],
                   selection=rec["selection"],material=rec["material"],**rec["counts"]))
        for phase in ("screening","encoded","windows"):
            for k,count in sorted(rec[phase].items()):
                t["intake"].append(dict(arm=split,phase=phase,classification=k,count=count))
        for k,r in zip(("course","dev","sealed"),rec["partitions"],strict=True):
            t["partitions"].append(dict(arm=split,section=k,**r))
        for x in rec["seating"]:t["audit"].append(dict(arm=split,**x))


def emit():
    t=defaultdict(list)
    quickstep(t)
    source(t)
    for i in range(1,4):
        courses(t,i)
        blue(t,i)
    paired(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("education_%s_%03d.csv"%(k,1+j//700),rows[j:j+700])
    print("EDUCATION",[(k,len(x))for k,x in t.items()])
    for cell in t["decision"]:print(cell)


if __name__=="__main__":emit()

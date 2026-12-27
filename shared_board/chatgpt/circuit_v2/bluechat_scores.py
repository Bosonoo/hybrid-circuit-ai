"""BLUECHAT. Merge replay-proven revision and anchor measurements, with text kept private."""
import sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import education_scores as e
from education_scores import HOME,w,read,indexed,has
import bluechat_run as tr
from test_bluechat_public import grade
import campfire_run as pump


def stories(t,d,i,n,writer):
    src=d/f"camp{n}"
    a,b=src/"exam.json",src/"repeat.json"
    if not has(a):return
    m,h=indexed(a)
    t["cuts"].append(dict(seed=i,arm="bluechat",step=n,label="camp",
                        status="replayed"if has(b)else"exam_only",evidence=h))
    if not has(b):return
    v,r=indexed(b)
    q=v["proof"]
    assert q==m["proof"] and q["writer"]==writer
    data,s=indexed(src/"voices.json")
    assert s==q["actual"]and w.stamp(data)==q["tickets"]
    assert q["summary"]==pump.totals(q["items"])and q["step"]==n and q["seed"]==i
    for k,j in q["code"].items():assert w.digest(Path(__file__).with_name(k+".py"))==j
    t["camp"].append(dict(seed=i,step=n,forward=h,reverse=r,writer=writer,tapes=s,
                     seconds=m["seconds"],again=v["seconds"],**q["summary"]))
    for u in q["items"]:t["stories"].append(dict(seed=i,step=n,**u))


def stage(t,i):
    loc=tr.place(Path(),i)
    if not has(loc/"start.json"):return
    d=HOME/loc
    first,h=indexed(loc/"start.json")
    meta=first["meta"]
    link=tr.validate(HOME,i,d,meta)
    last,best,failed,checks=tr.p.timeline(d,meta)
    config=w.stamp(meta)
    stats=meta["backing"]["plan"]["summary"]
    s=first["dev"]["scores"]
    t["sources"].append(dict(**link,origin=h,initial=s["nll"],chat_labels=s["labels"],
            chat_visits=stats["visits"],chat_targets=stats["labels"],chat_windows=stats["windows"],
            rate=meta["rate"],mix=meta["mix"],inputs=w.stamp(meta["backing"]),
            start_state=first["proof"],spec=config,scripts=w.stamp(meta["wrapper"])))
    if has(loc/"pre.json"):
        v,q=indexed(loc/"pre.json")
        assert v["config"]==config and sum(x["labels"]>0 for x in v["steps"])==10
        rep="pending"
        if has(loc/"replayed.json"):
            check,rep=indexed(loc/"replayed.json")
            assert check==v
        t["replays"].append(dict(seed=i,attempt=q,again=rep,prior=v["prior"],
                 replay=w.stamp(v["steps"]),recovered=int(rep!="pending")))
    old=0
    guidance={x[0]:x[2]for x in checks}
    for path in sorted(d.glob("record[0-9]*.json"),key=lambda f:int(f.stem[6:])):
        z,r=indexed(loc/path.name)
        seq=z["history"]
        j,n=z["step"],z["window"]
        assert path.name==f"record{n}.json" and w.digest(d/f"carry{n}.pt")==z["file"]
        active=sum(u["labels"]>0 for u in seq)
        assert j==old+active and len(seq)==n-z["start"]
        old=j
        mark=z["eval"]
        assert bool(mark)==(j>100)
        t["blocks"].append(dict(seed=i,step=j,window=n,extra=active,ignored=len(seq)-active,
                    covered=z["covered"],targets=z["targets"],file=z["file"],record=r,
                    previous=z["prior"],state=z["proof"],writer=z["writer"],part=z["part"],
                    seconds=z["seconds"],heat=max(z["heat"]),peak=z["peak"],
                    nll=mark["scores"]["nll"]if mark else -1.,streak=guidance.get(j,0),
                    terminal=int(has(loc/"done.json")and j==last["step"])))
        tag=loc/f"fastblock{n}.json"
        if has(tag):
            speed,c=indexed(tag)
            assert speed["record"]==r and speed["updates"]==active and speed["previous"]==z["prior"]
            t["engine"].append(dict(seed=i,step=j,receipt=c,count=active,peak=speed["peak"],
                            check=speed["thermal_checks"],pause=speed["paused"],building=speed["compiled"]))
        for b in range(0,len(seq),100):
            chunk=seq[b:b+100]
            used=[u for u in chunk if u["labels"]]
            t["curve"].append(dict(seed=i,first=chunk[0]["window"],last=chunk[-1]["window"],step=chunk[-1]["step"],
                    targets=sum(u["labels"]for u in used),used=len(used),trace=w.stamp(chunk),
                    prior=sum(u["old_labels"]for u in used),
                    **{k:math.fsum(u[k]for u in used)/max(1,len(used))for k in ("source","loss","rate","norm","rehearsal")}))
        if j>=1000 and (j==1000 or j==last["step"]):
            e.old_sitting(t,loc,i,"bluechat",j,z["writer"])
            e.daily(t,loc,i,"bluechat",j,z["writer"])
            stories(t,loc,i,j,z["writer"])
    if has(loc/"done.json"):
        end,f=indexed(loc/"done.json")
        assert end["history"]==checks and end["final"]==last["record"] and end["status"]=="complete"
        t["ends"].append(dict(seed=i,receipt=f,covered=end["used"],**last))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):stage(t,i)
    grade(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output(f"bluechat_{k}_{j//700+1:03d}.csv",rows[j:j+700])
    print("BLUECHAT",t["progress"],t["decision"])

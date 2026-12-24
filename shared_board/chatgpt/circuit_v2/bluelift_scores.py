"""BLUELIFT. Merge replay-proven revision and anchor measurements, with text kept private."""
import sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import education_scores as e
from education_scores import HOME,w,read,indexed,has
import bluelift_run as tr
from test_bluelift_public import grade
import campfire_run as pump


def stories(t,d,i,n,writer):
    src=d/f"camp{n}"
    a,b=src/"exam.json",src/"repeat.json"
    if not has(a):return
    m,h=indexed(a)
    t["cuts"].append(dict(seed=i,arm="bluelift",step=n,label="camp",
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
    old,root,r,base,meta=tr.anchor(HOME,i)
    start,h=indexed(loc/"start.json")
    assert start["proof"]==r["proof"]and start["writer"]==r["writer"]and start["dev"]["scores"]==r["eval"]["scores"]
    ending,best,failed,checks=tr.chain(HOME/loc,meta)
    extra=meta["revision"]
    cfg=w.stamp(meta)
    matched=extra["control"]["step"]
    t["origins"].append(dict(seed=i,fork=base["step"],matched=matched,origin=h,
          writer=r["writer"],source=base["record"],window=base["window"],state=start["proof"],
          initial=extra["initial"],spec=cfg,choice=extra["choice"],mix=meta["mix"],floor=meta["end_rate"],
          windows=meta["backing"]["plan"]["summary"]["windows"],baseline=r["eval"]["scores"]["nll"],
          scripts=w.stamp(extra["program"]),first=w.stamp(start["first"])))
    if has(loc/"pre.json"):
        pre,y=indexed(loc/"pre.json")
        seen=has(loc/"replayed.json")
        if seen:
            back,k=indexed(loc/"replayed.json")
            assert pre==back
        assert pre["config"]==cfg and pre["previous"]==base["record"]and sum(v["labels"]>0 for v in pre["rows"])==10
        t["pre"].append(dict(seed=i,step=base["step"],attempt=y,replayed=int(seen),
                      proof=w.stamp(pre["rows"]),again=k if seen else "pending"))
    for j,value,streak in checks:
        path,rec=tr.find(HOME/loc,j)
        z,receipt=indexed(loc/path.name)
        assert rec==z and w.digest(HOME/loc/f"carry{z['window']}.pt")==z["file"]
        if j<=matched:tr.compare(old,j,z["history"],z["covered"])
        active=[u for u in z["history"]if u["labels"]]
        rates=[b["rate"]for b in active]
        avg=lambda k:math.fsum(v[k]for v in active)/len(active)
        t["blocks"].append(dict(seed=i,step=j,window=z["window"],first=z["start"]+1,targets=z["targets"],
                    covered=z["covered"],record=receipt,previous=z["prior"],state=z["proof"],writer=z["writer"],
                    change=z["part"],file=z["file"],series=w.stamp(z["history"]),count=len(active),
                    lo=min(rates),hi=max(rates),source=avg("source"),rehearsal=avg("rehearsal"),norm=avg("norm"),
                    seconds=z["seconds"],peak=z["peak"],heat=max(z["heat"]),streak=streak,**z["eval"]["scores"]))
        if j==matched or j==ending["step"]:
            e.old_sitting(t,loc,i,"bluelift",j,z["writer"])
            e.daily(t,loc,i,"bluelift",j,z["writer"])
            stories(t,loc,i,j,z["writer"])
    if has(loc/"done.json"):
        end,f=indexed(loc/"done.json")
        assert end["history"]==checks and end["last"]==ending
        t["ends"].append(dict(seed=i,receipt=f,covered=end["covered"],**ending))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):stage(t,i)
    grade(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output(f"bluelift_{k}_{j//700+1:03d}.csv",rows[j:j+700])
    print("BLUELIFT",t["progress"],t["decision"])

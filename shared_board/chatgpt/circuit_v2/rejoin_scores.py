"""Recount the resumption comparison in matched saved worlds."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from mid_scores import verify,combined
from ordered_scores import read
from pause_scores import review,summarise


def count(pair,action):
    a,b=pair
    for field in ("board","requests","prompt","choices","ink"):
        assert a[field]==b[field],field
    for x,y in zip(a["replies"],b["replies"],strict=True):
        for field in ("request","heard","question","stop","first","complete","down","up"):
            assert x[field]==y[field],field
        if action=="join":
            assert x["endpoint"]==y["endpoint"] and x["cut"]==y["cut"]


def deltas(rows):
    for a,b in rows:
        for k in ("id","layout","arm","input","prefix","foreign","decision_ok"):
            assert a[k]==b[k],k
    old=sum(a["complete"] for a,_ in rows)
    new=sum(b["complete"] for _,b in rows)
    solved=sum(not a["complete"] and b["complete"] for a,b in rows)
    lost=sum(a["complete"] and not b["complete"] for a,b in rows)
    assert old+solved-lost==new
    return dict(n=len(rows),before=old,after=new,gained=solved,lost=lost,
        unsafe_before=sum(a["unsafe"] for a,_ in rows),unsafe_after=sum(b["unsafe"] for _,b in rows),
        new_unsafe=sum(not a["unsafe"] and b["unsafe"] for a,b in rows))


def emit():
    fits=[]
    for p in sorted(report.DATA.glob("v2*/rejoin.json")):
        z=read(p)
        assert z["verified"] and not z["usd"] and not z["os_input"]
        a=z["practice"]
        b=z["held"]
        assert a["n"]==b["n"]==4096 and a["origin"]!=b["origin"]
        assert z["neutral"]==0. and z["updates"]==0
        fits.append(dict(run=p.parent.name,seed=z["seed"],stage=z["stage"],checkpoint=z["checkpoint"],
           solves=z["solves"],digest=z["sha256"],before=z["source"],bias=z["coeff"][0],
           weight=z["coeff"][1],training=a["right"],separate=b["right"],size=a["n"],
           low=b["lowest_positive"],high=b["highest_negative"],neutral=z["neutral"],
           additions=z["dimensions"]["additions"],live=sum(z["dimensions"]["state"].values())))
    if fits:
        report.output("rejoin_fit.csv",fits)
    paired=[]
    for task,stem in (("join","cut"),("return","pause")):
        finished=defaultdict(dict)
        for folder in sorted({p.parent for p in report.DATA.glob("v2*/"+task+"_[0-9]*.json")}):
            info=read(folder/"settings.json")
            if info.get("task")!=task or info.get("mode") is not None:
                continue
            arm=info["stage"].removeprefix("rehearse_")
            if arm not in ("recent_speed","rejoin","erased"):
                continue
            paths=[folder/f"{task}_{o}.json" for o in info["origins"]]
            if not all(p.is_file() for p in paths):
                continue
            src=report.DATA/info["previous"]
            peer=read(src/"settings.json")
            assert peer["task"]==stem and peer["digest"]==info["digest"]
            keys=info["seed"],info["split"],info["device"],tuple(info["origins"])
            exams=[]
            trials=[]
            for o,p in zip(info["origins"],paths,strict=True):
                r=read(p)
                q=read(src/f"{stem}_{o}.json")
                if task=="join":
                    verify(q,r)
                else:
                    review(r,folder)
                exams.append(q)
                trials.append(r)
            assert arm not in finished[keys]
            finished[keys][arm]=folder.name,exams,trials
        for (seed,split,device,origins),pool in finished.items():
            for u,v in (("recent_speed","rejoin"),("recent_speed","erased"),("erased","rejoin")):
                if u not in pool or v not in pool:
                    continue
                first,prior,a=pool[u]
                second,next_,b=pool[v]
                for pair in zip(prior,next_,strict=True):
                    count(pair,task)
                scores=combined if task=="join" else summarise
                good=scores(b)["thresholds"]
                all_rows=[r for x,y in zip(a,b,strict=True) for r in zip(x["rows"],y["rows"],strict=True)]
                meta=dict(task=task,split=split,seed=seed,device=device,parent=first,trial=second,
                       eligible=split!="check",thresholds=good)
                for arm in ("change","original","wait","near"):
                    batch=[r for r in all_rows if r[0]["arm"]==arm]
                    assert len(batch)*4==len(all_rows)
                    paired.append(dict(**meta,arm=arm,**deltas(batch)))
    if paired:
        report.output("rejoin_pairs.csv",paired)


if __name__=="__main__":
    emit()

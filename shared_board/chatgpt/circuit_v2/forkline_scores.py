"""FORKLINE. Only synthetic categorical grades, measurements and file receipts."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import forkline_run as r
from test_forkline_public import check


def receipt(p):
    s=report.read(p)
    return s,report.FILES[p.as_posix()]


def emit():
    t=defaultdict(list)
    for a in r.MODES:
        for i in (1,2,3):
            d=r.site(Path(),i,a)
            last=0
            tag=dict(arm=a,seed=i)
            checked=(report.DATA/d/"check.json").exists()
            for j in r.SAVES:
                name=d/f"step{j}.json"
                if not (report.DATA/name).exists():break
                v,h=receipt(name)
                assert v["step"]==j and v["file"]==r.sha(report.DATA/name.with_suffix(".pt"))
                t["snapshots"].append(dict(**tag,**v,ticket=h))
                last=j
            if not last:continue
            trial="pending"
            if (report.DATA/d/"fit.json").exists():fit,trial=receipt(d/"fit.json")
            t["attempts"].append(dict(**tag,last=last,trial=trial,checked=int(checked)))
            if not checked:continue
            exam,rep=receipt(d/"check.json")
            cfg=fit["config"]
            assert exam["config"]==cfg and exam["original"]==trial and cfg["scripts"]==r.scripts()
            assert cfg["source"]==r.sha(r.base.site(report.DATA,i,cfg["model"])/"check.json")
            assert cfg["seed"]==i and cfg["arm"]==a and len(fit["durations"])==1280
            assert len(fit["tape"])==10 and exam["replay"]==r.c.seal(fit["tape"])
            assert exam["result"]==r.c.measure(fit["curve"],exam["exam"]["reserved"])
            assert exam["stability"]==r.c.stability(fit["curve"],exam["result"])
            for mark in t["snapshots"][-len(r.SAVES):]:
                assert mark["config"]==r.c.seal(cfg)
                assert r.c.seal(fit["curve"][:1+mark["step"]//25])==mark["curve"]
            t["fits"].append(dict(**{k:v for k,v in cfg.items()if k!="scripts"},code=r.c.seal(cfg["scripts"]),
                 **exam["exam"],again=rep,trial=trial,restart=exam["replay"],offset=fit["offset"],
                 seconds=fit["elapsed"],active_seconds=sum(fit["durations"]),recheck=exam["elapsed"]))
            for j,z in enumerate(fit["curve"]):
                t["series"].append(dict(**tag,**z,elapsed=fit["durations"][j-1]if j else 0.))
    check(t)
    for name,rows in t.items():
        for j in range(0,len(rows),500):
            report.output(f"forkline_{name}_{1+j//500:03d}.csv",rows[j:j+500])
    print("FORKLINE",len(t["attempts"]),len(t["results"]),t["decisions"])

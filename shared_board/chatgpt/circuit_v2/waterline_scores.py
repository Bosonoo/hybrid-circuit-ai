"""Regenerate the original frozen decisions and compare outcomes on both releases."""
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waterline as trial
import report


def evidence(t,h,a,i,take):
    p=trial.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    tag=dict(actor=a,seed=i)
    cfg=take(p/"settings.json")
    assert cfg==trial.config(h,a,i)
    t["config"].append(dict(**tag,source=trial.digest(p/"settings.json"),protocol=cfg["protocol"],
           model=cfg["model"],course=cfg["course"],history=cfg["history"],prior=cfg["prior"],
           word=cfg["tests"][0],opening=cfg["tests"][1],cost=cfg["cost"],
           **{"scale_"+str(n):v for n,v in enumerate(cfg["scales"])},
           **{"module_"+n:v for n,v in cfg["code"].items()}))
    if not (p/"result.json").exists():
        return
    r,items,old=trial.examine(h,a,i)
    assert r==take(p/"result.json")
    ok=int((p/"restart.json").is_file())
    if ok:
        assert take(p/"restart.json")==trial.repeat(p)
    t["signals"].extend(dict(**tag,**z) for z in items)

    def publish(label,data,proof):
        m=dict(**tag,gate=label)
        for name in ("outcomes","events"):
            t[name].extend(dict(**m,**z) for z in data[name])
        t["results"].append(dict(**m,verified=ok,source=trial.digest(p/"result.json"),
                 release=proof,signals=r["items"],raw=r["raw"],scores=trial.signature(data),**data["gate"]))

    publish("original",old,cfg["prior"])
    ref=trial.second
    q=ref.folder(h,a,i)
    if (q/"restart.json").is_file():
        assert ref.replay(q)==take(q/"restart.json")
        prior=take(q/"settings.json")
        assert prior==ref.settings(h,a,i)
        w=take(trial.base.folder(h,a,i)/"fit.json")["weights"]
        previous,_,rows=ref.verified(h,a,i,prior,w,take)
        assert previous==take(q/"result.json")
        publish("release",trial.assess(items,rows),trial.digest(q/"result.json"))


def emit():
    torch.set_num_threads(1)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in trial.PARENTS:
            evidence(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for name,data in t.items():
        n=640 if name=="signals" else 1360
        for k in range(0,len(data),n):
            report.output("waterline_"+name+"_%02d.csv"%(1+k//n),data[k:k+n])
    print("WATERLINE",len(t["signals"]),len(t["outcomes"]),len(t["events"]),len(t["results"]))


if __name__=="__main__":
    emit()

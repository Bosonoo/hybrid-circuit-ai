"""WORDCURRENT. Matched adaptation without an interpreter or examiner at test."""
from pathlib import Path
from collections import defaultdict
import sys
import hashlib
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrent_cell as cell
from wordcurrent_cell import task,prior,STEPS,BATCH,RATE,TESTS
import turnphrase_run as old
from turnphrase_run import study,digest,read,keep

LOCK="532c15b816e2f424a6a9e7f4bdb7af8bbdbfeab05a7eda097994fb4552f81584"
CODE=sorted({*old.CODE,"wordcurrent_cases","wordcurrent_cell","wordcurrent_run"})
TARGET=("extra","unseen","window")


def folder(h,i,k):
    return h/("v2wordcurrent"+k+str(i))


def config(h,i,k,get=read):
    root=old.folder(h,i,k)
    proof=get(root/"settings.json")
    assert proof==dict(old.config(h,i,k,get),torch=proof["torch"])
    assert get(root/"restart.json")==old.verify(root,get(root/"result.json"))
    return dict(seed=i,kind=k,source=digest(root/"restart.json"),lock=LOCK,
           steps=STEPS,batch=BATCH,rate=RATE,clip=1.,salt=task.SALT,
           words=len(task.practice_words()),arms=list(task.PROTOCOL),
           panels=list(task.PANELS),tests=list(TESTS),numpy=str(np.__version__),
           torch=str(torch.__version__),files={q:digest(Path(__file__).with_name(q+".py")) for q in CODE})


def summarize(events):
    rows=[]
    for deck in task.PANELS:
        masks={k:z[deck]["normal"] for k,z in events.items()}
        extra={t:events["word"][deck][t] for t in TESTS[1:]}
        data={"plain":masks.pop("frozen"),**masks,**extra}
        for row in old.contrast(data):
            arm=row["arm"]
            row["arm"]="frozen" if arm=="plain" else arm
            rows.append(dict(panel=deck,**row))
    lookup={(r["panel"],r["arm"]):r for r in rows}
    def pairs(panel,arm):
        return lookup[panel,arm]["pairs"]
    absolute=all(pairs(d,"word")>=64 for d in TARGET)
    better=all(pairs(d,"word")-max(pairs(d,q) for q in ("dense","pulse"))>=16 for d in TARGET)
    retained=all(pairs(d,"word")>=pairs(d,"frozen")-3 for d in ("values","clean"))
    updates=all(lookup[d,"word"][k]-lookup[d,"frozen"][k]<=3 for k in ("false_adopt","false_reject")
                for d in ("clean","values"))
    # Require interpretable, selective interference on both interventions.
    effect={n:sum(pairs(d,"word")-pairs(d,n) for d in TARGET) for n in TESTS[1:]}
    causal=effect["bypass"]>0 and effect["swap_edit"]>0 and effect["swap_query"]>0
    passed=absolute and better and retained and updates and causal
    return dict(totals=rows,decision=dict(absolute=int(absolute),better=int(better),
        retained=int(retained),updates=int(updates),intervention=int(causal),passed=int(passed),**effect))


def fit(p,oldnet,i,variant):
    start=time.perf_counter()
    net,stats,history=cell.learned(oldnet,variant,i)
    path=p/(variant+".pt")
    if not path.exists():
        tmp=path.with_suffix(".incoming")
        with tmp.open("xb") as out:
            torch.save(net.state_dict(),out)
        tmp.rename(path)
    restored=torch.load(path,map_location="cpu",weights_only=True)
    assert set(restored)==set(net.state_dict())
    assert all(torch.equal(v,restored[k]) for k,v in net.state_dict().items())
    keep(p/(variant+".json"),dict(setup=digest(p/"settings.json"),variant=variant,
         stats=stats,trace=history,seconds=time.perf_counter()-start,model=digest(path)))


def inspect(p,get=read):
    records={}
    same={}
    for q in task.PROTOCOL:
        f=p/(q+".json")
        if not f.exists():
            continue
        z=get(f)
        assert z["setup"]==digest(p/"settings.json") and z["variant"]==q
        assert digest(p/(q+".pt"))==z["model"]
        if q=="frozen":
            assert not z["trace"]
        else:
            assert z["trace"][-1]["step"]==STEPS
            assert all(np.isfinite(t) for row in z["trace"] for k,t in row.items() if k!="seen")
            for row in z["trace"]:
                assert same.setdefault(row["step"],row["seen"])==row["seen"]
        records[q]=z
    assert len({v["stats"]["zero"] for v in records.values()})<=1
    if {"dense","word"}<=records.keys():
        assert records["dense"]["stats"]["parameters"]==records["word"]["stats"]["parameters"]
    return records


@torch.no_grad()
def evaluate(h,i,k,parent,fit):
    p=folder(h,i,k)
    models={}
    events={}
    head,_=study.inputs(h,i,k)
    w={"joint":torch.tensor(fit["weights"]["joint"],dtype=torch.float64)}
    control=read(old.folder(h,i,k)/"result.json")["events"]
    full=read(study.folder(h,i,k)/"result.json")["events"]["matched"]["values"]["clean"]
    assert len(inspect(p))==4
    for variant in task.PROTOCOL:
        models[variant]=digest(p/(variant+".json"))
        net=cell.Reader(parent,variant)
        net.load_state_dict(torch.load(p/(variant+".pt"),weights_only=True,map_location="cpu"),strict=True)
        net.eval().requires_grad_(False)
        reference=cell.Reader(parent,variant)
        for name in ("contact","basis"):
            if hasattr(net,name):
                assert torch.equal(getattr(reference,name),getattr(net,name))
        events[variant]=cell.evaluate(net,head,w)
        if variant=="frozen":
            for d,z in control.items():
                new=events[variant][d]["normal"]
                assert z["plain"]["state"]==new["state"] and z["plain"]["mask"]==new["mask"]
            raw=events[variant]["clean"]["normal"]["mask"]
            for key in ("joint","direct","visible","explicit","swap_direct","swap_file"):
                assert full[key]==raw[key]
    return dict(config=digest(p/"settings.json"),models=models,events=events,**summarize(events))


def verify(p,obj):
    assert obj["config"]==digest(p/"settings.json")
    assert obj["models"]=={q:digest(p/(q+".json")) for q in task.PROTOCOL}
    assert obj==dict(obj,**summarize(obj["events"]))
    return dict(result=digest(p/"result.json"),shape=len(obj["totals"]))


def run(h,i,k,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("fit","repeat")
    study.old.old.configure()
    assert task.design()==LOCK
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    keep(p/"settings.json",config(h,i,k))
    parent,data=study.source(h,i,k,"matched")
    if phase=="fit":
        for q in task.PROTOCOL:
            if not (p/(q+".json")).is_file():
                fit(p,parent,i,q)
            print(k,i,phase,q,"ready",flush=True)
    obj=evaluate(h,i,k,parent,data)
    if phase=="repeat":
        assert read(p/"result.json")==obj
    keep(p/"result.json",obj)
    proof=verify(p,obj)
    if phase=="repeat":
        keep(p/"restart.json",proof)
    print(i,k,phase,obj["decision"])
    print([[r["pairs"] for r in obj["totals"] if r["panel"]==d and r["arm"] in task.PROTOCOL]
         for d in task.PANELS])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])

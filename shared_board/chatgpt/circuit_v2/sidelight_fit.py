"""SIDELIGHT. Train only the decision to inspect. No new global language weights."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marginalia_run as parent
from marginalia_run import PARENTS,read,store,digest,signature
import midstream_run as base
import sidelight_lessons as task
from sidelight_cell import (fit,projection,schedule,measure,calibration,tune,FEATURES,RIDGE)

FILES=("sidelight_lessons","sidelight_cell","sidelight_fit","autograph_course",
       "midstream_run","midstream_cases","marginalia_run","marginalia_cell")


def folder(h,a,i):
    return h/("v2sidelight"+a+str(i))


def settings(h,a,i):
    old=parent.folder(h,a,i)
    cfg=parent.design(h,a,i)
    assert read(old/"settings.json")==cfg
    assert read(old/"restart.json")["source"]==digest(old/"result.json")
    return dict(actor=a,seed=i,weights=cfg["model"],body=cfg["count"],sight=signature(cfg),
                course=task.lock(),practice=task.SIZES["lesson"],tuning=task.SIZES["tune"],
                check=task.SIZES["blind"],thresholds=signature(task.CANDIDATES),fee=task.COST,
                features=list(FEATURES),ridge=RIDGE,added=len(FEATURES)+1,
                framework=str(torch.__version__),
                code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def seal(data):
    t=sha256()
    for x,y,n in data:
        t.update(x.numpy().tobytes())
        t.update(y.numpy().tobytes())
        t.update(str(n).encode())
    return t.hexdigest()


def inspect(p,take=read):
    train=take(p/"fit.json")
    assert train["settings"]==digest(p/"settings.json")
    assert train["weights"]==signature([train["w"],train["threshold"]])
    assert train["threshold"] in task.CANDIDATES and len(train["w"])==len(FEATURES)+1
    return train


def evidence(p,take=read):
    result=take(p/"blind.json")
    assert result["trained"]==digest(p/"fit.json")
    return result


def report(train,test):
    return dict(calibration=train["weights"],scores=signature(test["result"]),held=test["record"])


@torch.inference_mode()
def run(h,a,i,restart=False):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=settings(h,a,i)
    meta=p/"settings.json"
    if not meta.is_file():
        assert not restart
        store(meta,cfg)
    assert read(meta)==cfg
    start=time.monotonic()
    reader,mask,_=base.restore(h,a,i)
    rails=projection(reader,mask)
    def make(k):
        return calibration(reader,mask,rails,task.lessons(k))
    if not restart:
        x=make("lesson")
        w=fit(x)
        z=make("tune")
        bound=tune(schedule(z,w))
        one=dict(settings=digest(meta),w=w,threshold=bound,weights=signature([w,bound]),
            lesson=measure(schedule(x,w),bound),tune=measure(schedule(z,w),bound),
            signals=seal(x),validation=seal(z),pins=sha256(rails.numpy().tobytes()).hexdigest())
        if not (p/"fit.json").exists():
            store(p/"fit.json",one)
        assert one==inspect(p)
        print(a,i,bound,one["tune"],flush=True)
    train=inspect(p)
    assert train["pins"]==sha256(rails.numpy().tobytes()).hexdigest()
    v=make("blind")
    blind=dict(trained=digest(p/"fit.json"),record=seal(v),
                result=measure(schedule(v,train["w"]),train["threshold"]))
    if not (p/"blind.json").exists():
        assert not restart
        store(p/"blind.json",blind)
    assert evidence(p)==blind
    if restart:
        label=p/"check.json"
        replay=report(train,blind)
        if not label.exists():
            store(label,replay)
        assert read(label)==replay
    print(a,i,restart,blind["result"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))

"""SAFEKEEP. Correct the legacy comparator's matrix construction before the first score.

The general FLYLEAF matrix also expects unrelated unused controls. Only
its 'early' columns are used here. Build those columns directly.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from safekeep_run import (spec,folder,H,old,verify,signature,digest,train,early,extended,
                          rc,c,fly,src,second,grade,PARENTS,assess)


def version():
    return dict(script=digest(Path(__file__)),columns=list(c.fly.FIELDS),read="early")


def evaluate(data,name,q,w):
    x=np.asarray([[r[k] for k in c.fly.FIELDS] for r in q],dtype=np.float64)
    values=c.fly.signals(x,np.asarray([r["match"] for r in q],dtype=np.float64))
    assert values.shape==(len(q),15)
    original=c.fly.predict(values,np.asarray(w["full"]))
    choices=[c.branches(w["slope"],r["match"],val,r["trace"]) for r,val in zip(q,original,strict=True)]
    cross=name in second.TEST
    tasks=("*","suggest","commit") if cross else ("*","primary",*grade.EVENTS)
    for r,act,raw in zip(q,choices,original,strict=True):
        data["trials"].append(dict(edition=name,panel=r["panel"],draw=r["draw"],j=r["j"],event=r["event"],
            match=r["match"],legacy=float(raw),**r["fore"],**r["trace"],
            **{k:r[k] for k in ("direct","own","direct_stale","own_stale","direct_imagined","own_imagined",
                              "direct_reply","own_reply")},
            **{"ask_"+k:v for k,v in act.items()}))
    for arm in c.ARMS:
        responses=[c.choice(r,act[arm]) for r,act in zip(q,choices,strict=True)]
        for task in tasks:
            sel=[x for r,x in zip(q,responses,strict=True)
                      if task=="*" or r["event"]==task or task=="primary" and r["event"] in grade.PRIMARY]
            data["totals"].append(dict(edition=name,arm=arm,task=task,**c.total(sel),verified=signature(sel)))
        data["pairs"].append(dict(edition=name,arm=arm,**c.summary(q,responses)))


def experiment(a,i,s):
    rails=rc.alphabet()
    decode=fly.decoder(H)
    w=train(a,i,rails,decode)
    _,raw,later,_,sig=src.prior(rails,a,i)
    left,right=early(rails,a,i,decode,raw,later)
    archive,proof_id=src.contrast(rails,a,i)
    groups=extended(rails,a,i,decode,archive)
    data=defaultdict(list)
    for name,q in [("first",left),("release",right),*((k,groups[k]) for k in second.TEST)]:
        evaluate(data,name,q,w)
    assert len(data["trials"])==1056
    return dict(config=signature(s),weights=w,traces=sig,other=proof_id,summary=assess(data),**data)


def once(a,i,restart):
    s=spec(a,i)
    p=folder(H,a,i)
    p.mkdir(exist_ok=True)
    if not (p/"settings.json").is_file():
        assert not restart
        old.store(p/"settings.json",s)
    assert old.read(p/"settings.json")==s
    if not (p/"adapter.json").is_file():
        assert not restart
        old.store(p/"adapter.json",version())
    assert old.read(p/"adapter.json")==version()
    t=time.perf_counter()
    d=experiment(a,i,s)
    if not (p/"result.json").is_file():
        assert not restart
        old.store(p/"result.json",d)
    assert old.read(p/"result.json")==d
    if restart:
        flag=verify(p,d)
        if not (p/"restart.json").is_file():
            old.store(p/"restart.json",flag)
        assert old.read(p/"restart.json")==flag
    print(a,i,"restart" if restart else "first",d["summary"],round(time.perf_counter()-t,2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("actor",choices=PARENTS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--restart",action="store_true")
    args=cli.parse_args()
    once(args.actor,args.seed,args.restart)

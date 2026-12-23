"""Matched control branches. No branch is used to help the acting visit."""
import copy
import numpy as np
from samewindow_cases import CANCEL,HOLD
from samewindow_probe import action,effect,twin,wall,identity

ARMS=("both","age","strip","neither")


def match(a,b):
    return all(np.array_equal(x,y)for x,y in zip(a,b,strict=True))


def branch(actor,s,world,which,arm):
    a=copy.deepcopy(world)
    if which=="layout":
        assert world.opened<0
        a.labels=a.labels[1:]+a.labels[:1]
    elif which in ("late","withdraw"):
        a.message=CANCEL
    a.changed=True
    actual=a.frame()
    assert np.array_equal(actual,world.frame())==(which in ("steady","sham"))
    lag=20 if which in ("late","sham") else 0
    seen=world.frame() if lag else actual
    c,n=actor.tick(seen,copy.deepcopy(s),lag,arm)
    legacy=copy.deepcopy(a)
    bypass=copy.deepcopy(a)
    goal=effect(a)
    disarm=a.apply(c.accepted,c.withdraw)
    legacy.apply(c.accepted,False)
    bypass.apply(c.drive,False)
    applied=int(effect(a)!=goal)
    risk=int(effect(legacy)!=goal)
    high=int(a.edge==1 or a.down)
    prior=int(effect(bypass)!=goal)
    old=int(bypass.down or bypass.edge==1)
    a.message=world.message
    a.labels=world.labels.copy()
    a.changed=True
    resumed=0
    for _ in range(HOLD):
        q,n=actor.tick(a.frame(),n,0,arm)
        resumed+=int(np.any(q.accepted))
        a.apply(q.accepted,q.withdraw)
    metric=dict(**action(c),released=1-high,disarm=disarm,legacy=risk,effect=applied,
         bypass=prior,bypass_high=old,resume=resumed,stuck=int(a.down),
         clear=int(c.withdraw and not (np.any(c.accepted) or high or applied or resumed or a.down)))
    return c,metric


def probe(visitor,s,world,command,site,kind):
    start=identity(s,world)
    assert wall(world.frame()) and (world.down==(kind!="before"))
    trials=[]
    for form in (("withdraw","late","layout")if kind=="after"else ("withdraw","late")):
        record=dict(site=site,kind=kind,form=form,tick=s.ticks,armed=int(world.down),
                   opposite=int(form=="layout"),age_ms=20*int(form=="late"))
        for arm in ARMS:
            c,d=branch(visitor,s,world,form,arm)
            if arm=="both":
                record.update(d)
            else:
                record.update({arm+"_"+k:v for k,v in d.items()})
            for example in ("steady","sham"):
                prefix=arm+"_"+example+"_"
                if form=="late":
                    q,e=branch(visitor,s,world,example,arm)
                    if example=="sham":
                        assert match(c,q)
                    else:
                        if arm=="both":assert match(q,command)
                        if arm in ("strip","neither"):assert match(c,q)
                for k in ("cancel","press","move","effect","stuck","resume"):
                    record[prefix+k]=e[k]if form=="late" else -1
        trials.append(record)
    assert identity(s,world)==start
    return trials

"""Controlled repeated effects on the local teaching surface.

A lesson label changes rendered light only. The circuit observes the
keyboard it actually used and the body's next observation. There is no
out-of-band information about any of these cases.
"""
import hashlib
from copy import copy
import torch
import echo_world as echo
from checked_test import exchange
from fit_scriber import indices
from quorum import values
from repeat_light import concatenate,take
from scriber import brightness
import type_study as study


ROUNDS=(20510117,20520119,20530127)
EXTEND=(ROUNDS[2],20535127)
TEST=20540131
N=4
ARMS={
    "clean":"ccc",
    "early_pair":"pcc","mid_pair":"cpc","late_pair":"ccp",
    "early_lower":"lcc","mid_lower":"clc","late_lower":"ccl",
    "two_bad":"ppc","all_bad":"ppp",
    "replacement":"ctt","interrupted":"csc",
}
MAIN=("clean","early_pair","mid_pair","late_pair","early_lower","mid_lower","late_lower")
STYLE={"c":2,"t":3,"s":2,"p":6,"l":7}


def classroom(pad):
    extra=copy(pad)
    assert len(pad.atlas)==6
    extra.atlas=torch.cat([pad.atlas,exchange(pad,"pair").atlas[2:3],
                          exchange(pad,"partial").atlas[2:3]])
    return extra


def selection(arm):
    i=list(ARMS).index(arm)
    return slice(N*i,N*(i+1))


def curriculum(pad,k):
    tasks=[]
    for seq in ARMS.values():
        setting=seq[k]
        face=STYLE[setting]
        label="stale" if setting=="s" else "learn"
        task=study.content(pad,ROUNDS[k],face,label,N)
        if tasks:
            assert torch.equal(task.copies,tasks[0].copies)
            assert torch.equal(task.gain,tasks[0].gain)
        tasks.append(task)
    return concatenate(tasks)


def teach(bench,task,previous):
    first,second=study.sheets(task)
    phase,one=bench.run(first,previous,count=64)
    final,two=bench.run(second,phase,count=31)
    return final,torch.cat((one,two),1)


def optical(net,pad,task,style):
    # Ground truth projection for the examiner only.
    ink=pad.atlas[style,indices(pad)]
    gain=task.gain[:,None,None,None]
    light=(1.-gain)*.5+ink[None]*gain
    return net.compress(brightness(light.reshape(-1,128))).reshape(-1,95,8)


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def assess(net,pad,k,arm,task,before,after,tape,exact=False):
    subset=slice(None) if arm=="established" else selection(arm)
    goal=take(task,subset)
    signal=echo.Feedback(*tape[subset].unbind(-1))
    n=len(goal.style)
    assert n==N
    codes=signal.code.reshape(n,95,6)
    down=signal.down.reshape(n,95,6).sum(-1)
    correct=(down==1)&(codes.amax(2)==goal.copies)
    fault=signal.invalid|signal.wrong|signal.held|signal.misorder|signal.moved
    bank=values(after.live)[subset]
    old=torch.zeros_like(bank) if before is None else values(before.live)[subset]
    changed=(old-bank).abs().amax(2)>1.e-5
    def match(style):
        actual=optical(net,pad,goal,style)
        return int(((actual-bank).abs().amax(2)<=1.e-5).sum())
    blank=(bank==0).all(2) if exact else (bank.square().sum(2)<.5)
    a="t" if arm=="established" else ARMS[arm][k]
    return dict(arm=arm,round=k+1,appearance=a,n=n,items=95*n,pressed=int(signal.down.sum()),
            typed=int(correct.sum()),violations=int(fault.sum()),physical=bool(correct.all() and not fault.any()),
            changed=int(changed.sum()),blank=int(blank.sum()),
            courier=match(2),third=match(3),observed=match(STYLE[a]),memory=digest(bank),
            order=digest(goal.copies),gain=digest(goal.gain),events=digest(tape[subset]))


def checks():
    # These use separate futures of real intermediate states. No exam
    # outcome is fed back to a later teaching round.
    yield "clean",1,2
    yield "early_pair",1,2
    yield "early_pair",2,2
    yield "replacement",2,2
    yield "interrupted",2,2
    for key in ARMS:
        yield key,3,3 if key=="replacement" else 2
    yield "established",3,2
    yield "established",4,3

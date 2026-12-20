"""SUNDIAL. Six colours and two kinds of pulse in a fictitious action display.
A key at the start says which pulse colour enacts the displayed symbol.
Neither appointments, an absolute clock nor an event counter are inputs.
"""
from typing import NamedTuple
from hashlib import sha256
import json
import numpy as np
import torch

SALT=7277207
TEST=7278769
BATCH=64
STEPS=1200
PANELS=("normal","dense","sparse","irregular","stretched","long","preview","many","repeat")


class Sample(NamedTuple):
    light:torch.Tensor
    goal:torch.Tensor
    time:torch.Tensor
    valid:torch.Tensor
    clock:np.ndarray


def code(a):
    h=sha256()
    for x in a:
        y=np.asarray(x)
        h.update(str((y.dtype,y.shape)).encode())
        h.update(y.tobytes())
    return h.hexdigest()


def sign(a):
    return sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest()


def histories(rng,n):
    pos=np.argsort(rng.random((n,24)),1)[:,:6]
    ticks=1+np.sort(pos,1)
    symbols=np.argsort(rng.random((n,6)),1)
    polarity=2*(np.argsort(rng.random((n,6)),1)<3).astype(np.int64)-1
    noise=rng.uniform(-1.,1.,(n,26)).astype(np.float32)
    return ticks,symbols,polarity,noise


def expand(arr):
    return np.repeat(arr,2,axis=0)


def cases(data,panel):
    ticks,symbols,polarity,noise=map(expand,data)
    n=ticks.shape[0]
    key=np.tile([1,-1],n//2)
    if panel=="repeat":
        # Use the same visible scene for both key assignments.
        for s in (-1,1):
            at=np.where(polarity==s)[1].reshape(n,3)
            i=np.arange(n)
            symbols[i,at[:,2]]=symbols[i,at[:,1]]
    if panel in ("preview","many"):
        # The extra disclosures in preview are inconsequential for the
        # original calibration only. A matched swapped case has more changes.
        rng=np.random.default_rng(TEST+27)
        choices=rng.random((n//2,24))
        choices[np.arange(n//2)[:,None],ticks[::2]-1]=2.
        extra=expand(1+np.argsort(choices,1)[:,:4])
        ids=expand(rng.integers(0,6,(n//2,4)))
        values=([-1,-1,-1,-1] if panel=="preview" else [-1,1,-1,1])
        signs=np.broadcast_to(values,ids.shape)
        ticks=np.column_stack((ticks,extra))
        order=np.argsort(ticks,1)
        ticks,symbols,polarity=[np.take_along_axis(x,order,1) for x in
               (ticks,np.column_stack((symbols,ids)),np.column_stack((polarity,signs)))]
    return ticks,symbols,polarity,noise,key


def samples(data,panel,practice=None):
    ticks,symbols,polarity,noise,key=cases(data,panel)
    n=len(key)
    # All physical pulses are on the same 40 ms boundaries. First sample
    # carries calibration at t=0 and has the same nominal dt everywhere.
    count=100 if panel in ("dense","long") else 25 if panel=="sparse" else 50
    if practice is not None:
        first=practice.integers(10,31,(n//2,25))
        changes=expand(np.stack([first,40-first],2).reshape(n//2,-1))
    elif panel=="irregular":
        rng=np.random.default_rng(TEST+223)
        pattern=np.array([[40,0,0,0],[8,32,0,0],[7,14,19,0],[7,11,10,12]])
        ix=rng.permutation(np.arange(25)%4)
        changes=np.broadcast_to(pattern[ix][pattern[ix]>0],(n,(ix+1).sum()))
    else:
        changes=np.full((n,count),40 if panel in ("sparse","stretched") else 10 if panel=="dense" else 20)
    dts=np.column_stack((np.full(n,20),changes))
    clock=dts.cumsum(1)-20
    scale=80 if panel in ("stretched","long") else 40
    assert (clock[:,-1]==25*scale).all()
    t=clock.shape[1]
    light=np.zeros((n,t,10),np.float32)
    light[:,:,0]=dts/20.-1.
    light[:,0,1]=key
    i=np.arange(n)
    light[:,:,9]=noise[i[:,None],clock//scale]
    where=np.stack([np.searchsorted(x,steps*scale) for x,steps in zip(clock,ticks,strict=True)])
    assert np.array_equal(clock[i[:,None],where],ticks*scale)
    light[i[:,None],where,2]=polarity
    light[i[:,None],where,3+symbols]=1.
    # The following arrays are loss and evaluation data only.
    seen=np.cumsum(np.abs(light[:,:,2])>0,axis=1)
    real=np.cumsum(light[:,:,2]==key[:,None],axis=1)
    change=polarity==key[:,None]
    indexes=np.where(change)[1]
    before=np.cumsum(change.sum(1))-change.sum(1)
    valid=real>=2
    last=(seen-1).clip(min=0)
    current=indexes[before[:,None]+(real-1).clip(min=0)]
    past=indexes[before[:,None]+(real-2).clip(min=0)]
    goal=np.stack([symbols[i[:,None],j] for j in (last,current,past)],2)
    time=np.stack([clock-ticks[i[:,None],j]*scale for j in (current,past)],2)
    return Sample(torch.from_numpy(light),torch.from_numpy(goal),torch.from_numpy(time),torch.from_numpy(valid),clock)


def course(seed,step):
    rng=np.random.default_rng(SALT+step*128+seed)
    raw=histories(rng,BATCH//2)
    return samples(raw,"normal",rng if step%2 else None)


def panel(name):
    assert name in PANELS
    return samples(histories(np.random.default_rng(TEST),128),name)


def check():
    pts={k:panel(k) for k in PANELS}
    raw=histories(np.random.default_rng(TEST),128)
    caseset={tuple(x) for x in np.column_stack(raw[:3])}
    assert len(caseset)==128
    normal=pts["normal"]
    for k,b in pts.items():
        assert b.valid[:,-1].all()
        assert torch.equal(b.light[::2,:,2:],b.light[1::2,:,2:])
        if k in ("dense","sparse","irregular","stretched","long"):
            assert torch.equal(b.goal[:,-1],normal.goal[:,-1])
            assert torch.equal(b.time[:,-1],normal.time[:,-1]*(2 if k in ("stretched","long") else 1))
    # The first half of each pair has four additional previews only.
    assert torch.equal(pts["preview"].goal[::2,-1,1:],normal.goal[::2,-1,1:])
    assert torch.equal(pts["preview"].time[::2,-1],normal.time[::2,-1])
    assert torch.equal(pts["repeat"].goal[:,-1,1],pts["repeat"].goal[:,-1,2])
    return {k:code(b) for k,b in pts.items()}


def seal():
    held=histories(np.random.default_rng(TEST),128)
    deck={tuple(x) for x in np.column_stack(held[:3])}
    keys=[]
    for i in (1,2,3):
        h=sha256()
        for step in range(1,STEPS+1):
            rng=np.random.default_rng(SALT+step*128+i)
            raw=histories(rng,BATCH//2)
            for a in raw:
                h.update(a.tobytes())
            assert not any(tuple(x) in deck for x in np.column_stack(raw[:3]))
        keys.append(h.hexdigest())
    return sign(dict(train=keys,test=check(),batch=BATCH,steps=STEPS))

"""SUNDIALR. Keep all events, durations and total sample budget fixed."""
from hashlib import sha256
import numpy as np
import torch
from sundial_world import (Sample,SALT,TEST,BATCH,STEPS,PANELS as PRIOR,
    histories,samples,code,sign,panel as first,seal as old_seal)

HOLD=7341181
NOVEL=("second","thirds","mixed")
PANELS=(*PRIOR,*NOVEL)
CYCLE=(1,2,1,4)
PATTERN=((40,),(11,29),(12,15,13),(6,12,8,14),(9,7,6,8,10))


def resample(raw,steps):
    # Use exactly the original sparse event generator. The only events
    # are at the right edge of a span. Additional frames have no pulse.
    old=samples(raw,"sparse")
    n=len(old.light)
    assert len(steps)==n//2 and (steps>0).all()
    clock=np.repeat(np.column_stack((np.zeros(len(steps),dtype=np.int64),steps.cumsum(1))),2,axis=0)
    i=np.arange(n)[:,None]
    j=clock//40
    assert np.all(clock[:,-1]==1000) and np.all(((clock%40)==0).sum(1)==26)
    x=old.light.numpy()[i,j].copy()
    x[:,1:,0]=np.repeat(steps,2,axis=0)/20.-1.
    x[clock%40!=0,1:9]=0.
    y=old.goal.numpy()[i,j].copy()
    ages=old.time.numpy()[i,j]+(clock%40)[:,:,None]
    valid=old.valid.numpy()[i,j]
    return Sample(*(torch.from_numpy(a) for a in (x,y,ages,valid)),clock)


def schedule(k,n,rng):
    b=CYCLE[(k-1)%4]
    if b==1 or ((k-1)//4)%2==0:
        return np.full((n,25*b),40//b,dtype=np.int64)
    if b==2:
        first=rng.integers(10,31,(n,25))
        return np.stack([first,40-first],2).reshape(n,-1)
    shift=rng.integers(5,16,(n,25,2))
    return np.stack([shift,20-shift],3).reshape(n,-1)


def course(seed,step):
    rng=np.random.default_rng(SALT+step*128+seed)
    raw=histories(rng,BATCH//2)
    return resample(raw,schedule(step,BATCH//2,rng))


def panel(key):
    assert key in PANELS
    if key in PRIOR:
        return first(key)
    raw=histories(np.random.default_rng(HOLD),128)
    if key=="second":
        return samples(raw,"normal")
    if key=="thirds":
        return resample(raw,np.tile([13,14,13],(128,25)))
    # Vary the order of the instants too, keeping 75 steps in both panels.
    rows=[[v for j in range(25) for v in PATTERN[(j+p)%5]] for p in range(128)]
    return resample(raw,np.array(rows))


def seal():
    x=histories(np.random.default_rng(HOLD),128)
    cases={tuple(a) for a in np.column_stack(x[:3])}
    assert len(cases)==128
    def absent(r):
        assert all(tuple(a) not in cases for a in np.column_stack(r[:3]))
    absent(histories(np.random.default_rng(TEST),128))
    signatures=[]
    for i in (1,2,3):
        h=sha256()
        frames=0
        for k in range(1,STEPS+1):
            rng=np.random.default_rng(SALT+k*128+i)
            absent(histories(rng,BATCH//2))
            plan=schedule(k,BATCH//2,rng)
            h.update(plan.tobytes())
            frames+=BATCH*(plan.shape[1]+1)
        assert frames==STEPS*51*BATCH
        signatures.append(h.hexdigest())
    return sign(dict(prior=old_seal(),plans=signatures,new={p:code(panel(p)) for p in NOVEL}))

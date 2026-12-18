"""Sparse physical events and teaching targets. Only x enters the cell."""
import hashlib
from itertools import product
from typing import NamedTuple
import numpy as np
import torch

from interval import SCHEDULES,schedule


PRACTICE=20111021
HELD=20131039
STEPS=600
LENGTH=121
COUNT=32
SCALES=(2.,2.,2.,18.,10.,10.)


class Task(NamedTuple):
    x:torch.Tensor
    y:torch.Tensor
    mask:torch.Tensor
    ms:np.ndarray
    starts:np.ndarray
    digits:np.ndarray


def pairs(test):
    return [(a,b) for a,b in product(range(1,10),repeat=2) if ((a+2*b)%4==0)==test]


def digest(task):
    h=hashlib.sha256()
    for q in task:
        a=np.asarray(q)
        h.update(str((a.dtype,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def data(dts,starts,digits,flashes,steps,noise):
    n,t=dts.shape
    assert n==len(digits)==len(starts) and (dts[:,0]==20).all()
    ms=dts.cumsum(1)-20
    x=np.zeros((n,t,8),np.float32)
    x[:,:,0]=(dts-20.)/20.
    y=np.zeros((n,t,6),np.float32)
    active=np.ones_like(y,dtype=bool)
    for i in range(2):
        event=starts[:,i]
        x[np.arange(n),event,1+2*i]=1.
        x[np.arange(n),event,2+2*i]=(digits[:,i]-5.)/4.
        age=ms-ms[np.arange(n),event,None]
        active[:,:,1+i]=age>=0
        if i==0:
            y[:,:,0]=age/1000.
            active[:,:,0]=age>=0
        y[:,:,1+i]=(200*digits[:,i,None]-age)/1000.
    x[:,:,5]=flashes
    x[:,:,6]=steps
    x[:,:,7]=noise
    active[:,:,3]=active[:,:,1]&active[:,:,2]
    y[:,:,3]=digits.sum(1)[:,None]
    y[:,:,4]=flashes.cumsum(1)
    y[:,:,5]=steps.cumsum(1)
    y[~active]=0.
    y/=np.asarray(SCALES,dtype=y.dtype)
    return Task(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(active),ms,starts,digits)


def practice(seed,index,mixed):
    rng=np.random.default_rng(PRACTICE+7937*seed+index)
    n,t=COUNT,LENGTH
    choices=np.asarray(pairs(False))
    digits=choices[rng.integers(len(choices),size=n)]
    starts=np.column_stack((np.zeros(n,dtype=int),rng.integers(3,25,size=n)))
    flashes=(rng.random((n,t))<.064).astype(int)
    moves=rng.choice([-1,0,1],size=(n,t),p=[.06,.88,.06])
    noise=rng.uniform(-.5,.5,size=(n,t))
    dts=rng.integers(10,31,size=(n,t))
    dts[:,0]=20
    if not mixed:
        dts.fill(20)
    return data(dts,starts,digits,flashes,moves,noise)


def test(kind,reverse=False):
    assert kind in SCHEDULES
    cases=[(a,b,k*100) for a,b in pairs(True) for k in range(1,5)]
    dt=np.r_[20,schedule(kind)]
    n,t=len(cases),len(dt)
    ms=dt.cumsum()-20
    starts=np.zeros((n,2),dtype=int)
    flashes=np.zeros((n,t),dtype=int)
    moves=np.zeros((n,t),dtype=int)
    noise=np.zeros((n,t),dtype=np.float32)
    for j,(a,b,lag) in enumerate(cases):
        rng=np.random.default_rng(HELD+j)
        starts[j,int(not reverse)]=np.searchsorted(ms,lag)
        assert ms[starts[j].max()]==lag
        # One continuous-time event train, identical across frame rates.
        # No tick-count normalisation or task phase in the inputs.
        current=0
        while True:
            current+=int(rng.integers(66,241))
            if current>3000:
                break
            f=np.searchsorted(ms,current)
            flashes[j,f]=int(rng.random()<.55)
            moves[j,f]=rng.choice([-1,0,1])
        series=rng.uniform(-.5,.5,3001)
        noise[j]=series[ms]
    assert (starts.min(1)==0).all()
    return data(np.tile(dt,(n,1)),starts,np.array(cases)[:,:2],flashes,moves,noise)


def analyse(result,task):
    # No test masks or targets enter the network above.
    pred=result.detach().cpu().double().numpy()*np.array(SCALES)
    assert pred.shape==tuple(task.y.shape) and np.isfinite(pred).all()
    history=[]
    for j,(out,ms,starts,digits) in enumerate(zip(pred,task.ms,task.starts,task.digits,strict=True)):
        goals=ms[starts]+200*digits
        first=[]
        offsets=[]
        for k,t in enumerate(starts):
            selected=np.flatnonzero(out[t:,k+1]<=0.)
            contact=int(ms[t+selected[0]]) if len(selected) else None
            first.append(contact)
            offsets.append(None if contact is None else int(contact-goals[k]))
        elapsed=ms-ms[starts[0]]
        idx=(elapsed%100==0)&(elapsed>0)
        correct=np.floor(out[:,0]*10.+.5)==elapsed/100.
        short=idx&(elapsed<=2000)
        long=idx&(elapsed>2000)
        tied=goals[0]==goals[1]
        ordered=(None not in first and np.sign(first[0]-first[1])==np.sign(goals[0]-goals[1]))
        guess=np.rint(out[-1,3:]).astype(int)
        gold=np.rint(task.y[j,-1,3:].numpy()*np.array(SCALES[3:])).astype(int)
        final=guess==gold
        history.append(dict(index=j,digits=digits.tolist(),start=ms[starts].tolist(),
            deadlines=goals.tolist(),first=first,offsets=offsets,ordered=bool(ordered),tie=bool(tied),
            familiar=int(correct[short].sum()),short=int(short.sum()),long=int(correct[long].sum()),
            beyond=int(long.sum()),mae=float(np.abs(out[short,0]*1000.-elapsed[short]).mean()),
            guess=guess.tolist(),target=gold.tolist(),add=bool(final[0]),count=bool(final[1]),
            distance=bool(final[2])))
    return history


def grades(history):
    n=len(history)
    def total(k):
        return sum(x[k] for x in history)
    distinct=[r for r in history if not r["tie"]]
    d=dict(n=n,familiar=total("familiar"),short=total("short"),long=total("long"),beyond=total("beyond"),
           mae=total("mae")/n,distinct=len(distinct),ordered=sum(x["ordered"] for x in distinct),
           add=total("add"),count=total("count"),distance=total("distance"))
    for k,lab in enumerate(("a","b")):
        v=[r["offsets"][k] for r in history]
        d[lab+"_exact"]=v.count(0)
        d[lab+"_within"]=sum(t is not None and abs(t)<=20 for t in v)
        d[lab+"_miss"]=v.count(None)
    d["both"]=sum(all(v is not None and abs(v)<=20 for v in x["offsets"]) for x in history)
    d["passed"]=(d["familiar"]>=.9*d["short"] and d["long"]>=.8*d["beyond"]
         and d["ordered"]>=.95*len(distinct) and min(d["a_within"],d["b_within"])>=.85*n
         and min(d["add"],d["count"],d["distance"])>=.9*n)
    return d

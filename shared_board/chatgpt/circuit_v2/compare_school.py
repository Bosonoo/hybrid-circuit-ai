"""Isolated comparison curriculum. No application or model imports this teacher."""
from functools import lru_cache
import numpy as np
import torch
from gamut_world import SWATCH
from page_fit import symbols
from pause_school import answer
from visits import COLOURS


TRAIN=18711137
HELD=18731141
SAMPLES=SWATCH.astype(np.float64)/255.
PROXY=np.array([.2126,.7152,.0722])
BAND=.05
GAP=.04
NAMES=("darker","lighter","similar")
FRESH=20


def target(delta):
    return np.where(delta < -BAND,0,np.where(delta>BAND,1,2))


def phrase(offer,k):
    clause=("It would be darker.","It would be lighter.","About as bright.")[k]
    return clause+" Use "+COLOURS[offer]+"?"


def predicted(offer,earlier):
    return phrase(offer,int(target((SAMPLES[offer]-SAMPLES[earlier]) @ PROXY)))


def previous(rng,n):
    # Mixture of uniform RGB and a grey ramp biased towards black. Black
    # is needed even with a fixed named swatch that is already quite dark.
    data=rng.random((n,3))
    data[::4]=rng.random((len(data[::4]),1))**3
    dist=np.full(n,np.inf)
    for a in SAMPLES:
        dist=np.minimum(dist,np.square(data-a).sum(1))
    return data[dist>GAP**2]


def comparisons(seed,each,training):
    origin=(TRAIN if training else HELD)+seed
    clock=np.random.default_rng(origin)
    prior=previous(clock,320000 if training else 12000)
    stim=[]
    for named,provided in enumerate(SAMPLES):
        categories=target((provided-prior) @ PROXY)
        for kind in range(3):
            valid=np.flatnonzero(categories==kind)
            assert len(valid)>=each,(named,kind,len(valid),each)
            chosen=clock.choice(valid,each,replace=False)
            stim.append(prior[chosen])
    history=np.stack(stim,1).reshape(each*30,3)
    name=np.tile(np.arange(10).repeat(3),each)
    tone=target((SAMPLES[name]-history) @ PROXY)
    assert np.all(tone==np.arange(len(tone))%3)
    return name,history,tone


@lru_cache(maxsize=1)
def deck():
    old=[answer(k,j) for k in range(2) for j in range(10)]
    new=[phrase(j,k) for j in range(10) for k in range(3)]
    alphabet=symbols()
    length=max(map(len,old+new))+1
    right=torch.tensor([[alphabet.index(c) for c in s]+[0]+[-100]*(length-1-len(s)) for s in old+new])
    return old+new,right


def batch(steps,seed):
    name,history,tone=comparisons(seed,2*steps,True)
    why=np.tile(np.array([0]*10+[1]*10+[0]*60),steps)
    how=np.tile(np.array([0]*20+[1]*60),steps)
    names=np.column_stack((np.tile(np.arange(10),(steps,2)),name.reshape(steps,60))).reshape(-1)
    labels=np.column_stack((np.tile(np.arange(20),(steps,1)),(20+3*name+tone).reshape(steps,60))).reshape(-1)
    rgb=SAMPLES[names].copy()
    before=rgb.copy().reshape(steps,80,3)
    before[:,20:]=history.reshape(steps,60,3)
    rng=np.random.default_rng(TRAIN+seed+9389)
    rgb+=rng.uniform(-.0015,.0015,rgb.shape)
    t=lambda a:torch.from_numpy(a).float().reshape(steps,80,-1)
    return (t(np.eye(2)[why]),t(rgb.clip(0.,1.)),t(before),t(how),
             deck()[1][torch.from_numpy(labels)].reshape(steps,80,-1))


def held(seed,suite):
    if suite=="prior":
        name=np.tile(np.arange(10),2)
        role=np.arange(20)//10
        past=SAMPLES[name]
        changed=0.
        label=np.arange(20)
    else:
        changed=1.
        if suite=="continuous":
            name,past,tone=comparisons(seed,FRESH,False)
        else:
            name=np.arange(10).repeat(10)
            past=SAMPLES[np.tile(np.arange(10),10)]
            tone=target((SAMPLES[name]-past) @ PROXY)
        role=np.zeros(len(name),np.int64)
        label=20+3*name+tone
    rgb=SAMPLES[name]
    active=np.full((len(name),1),changed)
    return ([torch.from_numpy(a.copy()).float() for a in (np.eye(2)[role],rgb,past,active)],
            [deck()[0][j] for j in label])

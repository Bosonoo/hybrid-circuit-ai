"""Procedural screen and private scene labels. This module never feeds
a centre, object mask, teacher request or task identifier to the circuit.
"""
from typing import NamedTuple
from dataclasses import dataclass
import math

import numpy as np
import torch

from contract import CAP, Observation, Body, rest, limited


class Truth(NamedTuple):
    centre: torch.Tensor
    width: torch.Tensor
    present: torch.Tensor
    press: torch.Tensor


class Scenes(NamedTuple):
    light: torch.Tensor
    target: torch.Tensor
    width: torch.Tensor
    kind: torch.Tensor
    appear: torch.Tensor
    switch: torch.Tensor
    delay: torch.Tensor
    every: torch.Tensor
    start: torch.Tensor
    theme: torch.Tensor
    low: torch.Tensor


# Hidden simulator-only codes.
COLD,LATER,EMPTY,RELOCATE,REMOVE,LATE,TWIN=range(7)
NAMES=("cold","later","empty","relocate","remove","delay","twin")


def schedule(n,seed):
    codes=[]
    rng=np.random.default_rng(seed)
    for j in range(math.ceil(n/30)):
        block=[COLD]*9+[LATER]*9+[EMPTY]*5+[TWIN]+[RELOCATE,REMOVE,LATE]*2
        rng.shuffle(block)
        codes.extend(block)
    return codes[:n]


def make(seed,kinds,device,split="train",theme=None,low=None,gray=False):
    # The first index of light contains the rendered, empty background.
    # All frames are equally available to the examiner for paired replays.
    r=np.random.default_rng(seed)
    n=len(kinds)
    bg=np.empty((n,3,128,128),dtype=np.uint8)
    starts=r.uniform(3.,124.,size=(n,2))
    width=r.choice((4,6,8,10) if split=="train" else (5,7,9),size=n)
    modes=r.integers(0,2,n) if theme is None else np.full(n,theme)
    faint=r.random(n)<.2 if low is None else np.full(n,low)
    delays=np.zeros(n,dtype=np.int64)
    rates=np.ones(n,dtype=np.int64)
    seen=np.zeros(n,dtype=np.int64)
    times=r.integers(10,21,n)
    xy=np.empty((n,2,2),dtype=np.float32)
    for i,k in enumerate(kinds):
        tone=(42 if modes[i] else 199)+int(r.integers(-12,12))
        bg[i].fill(tone)
        for _ in range(int(r.integers(2,6))):
            x,y=r.integers(0,110,2)
            w,h=r.integers(15,65,2)
            bg[i,:,y:y+h,x:x+w]=np.clip(tone+int(r.integers(-46,47)),16,239)
        if k==LATER:
            seen[i]=r.integers(10,21)
        if k==LATE:
            delays[i]=r.integers(1,4)
            rates[i]=r.integers(2,4)
            seen[i]=r.integers(7,14)
        for j in (0,1):
            for _ in range(64):
                a=r.integers(3,125-width[i],2)
                centre=a+.5*(width[i]-1)
                if np.linalg.norm(centre-starts[i])>=24 and (not j or np.linalg.norm(centre-xy[i,0])>=36):
                    break
            xy[i,j]=centre
    frames=np.repeat(bg[:,None],3,axis=1)
    for i,k in enumerate(kinds):
        for j in (0,1):
            # Appearance varies with theme and independently with colour.
            contrast=int(r.integers(12,26) if faint[i] else r.integers(86,147))
            hue=(1.,.65,.15) if r.random()<.5 else (.15,.65,1.)
            if gray:
                hue=(1.,1.,1.)
            x,y=np.rint(xy[i,j]-.5*(width[i]-1)).astype(int)
            level=float(bg[i,0,y,x])
            channel=level+(1 if modes[i] else -1)*contrast*np.array(hue)
            channel=np.clip(channel,0,255).astype(np.uint8)
            for plane in ([1,2] if k==TWIN else [j+1]):
                frames[i,plane,:,y:y+width[i],x:x+width[i]]=channel[:,None,None]
    as_tensor=lambda a:torch.as_tensor(a,device=device)
    return Scenes(as_tensor(frames),as_tensor(xy),as_tensor(width).float(),as_tensor(kinds),
                 as_tensor(seen),as_tensor(times),as_tensor(delays),as_tensor(rates),
                 as_tensor(starts).float(),as_tensor(modes),as_tensor(faint))


def truth(scene,t):
    n=len(scene.kind)
    idx=torch.arange(n,device=scene.kind.device)
    exist=(t>=scene.appear) & (scene.kind!=EMPTY)
    exist=exist & ~((scene.kind==REMOVE)&(t>=scene.switch))
    other=(scene.kind==RELOCATE)&(t>=scene.switch)
    centre=scene.target[idx,other.long()]
    present=exist & (scene.kind!=TWIN)
    return Truth(centre,scene.width,present,torch.zeros_like(present)),exist.long()*(1+other.long())


def picture(scene,t,body,stamp=True):
    n=len(scene.kind)
    idx=torch.arange(n,device=body.cursor.device)
    source=(t//scene.every)*scene.every-scene.delay
    plane=truth(scene,source)[1]
    image=scene.light[idx,plane].float()*(1./255.)
    if stamp:
        # Render the actual cursor last. A 3x3 neutral cursor can
        # conceal central ink. No cursor-free layer enters the policy.
        mask=torch.arange(9,device=image.device)
        pos=body.cursor.round().long()
        point=pos[:,0]+128*pos[:,1]
        xy=point[:,None]+(mask%3-1)+128*(mask//3-1)
        image.flatten(2).scatter_(2,xy[:,None].expand(-1,3,-1),.98)
    age=(t-source).float()*.02
    return Observation(image,body.cursor,body.displacement,body.buttons,body.keys,
                       age*0.+.02,age,t%scene.every==0)


class TeacherState(NamedTuple):
    centre: torch.Tensor
    start: torch.Tensor
    initial: torch.Tensor
    duration: torch.Tensor
    step: torch.Tensor
    present: torch.Tensor


def begin(body):
    cursor=body.cursor
    z=cursor[:,0]*0.
    return TeacherState(cursor,cursor,cursor*0.,z+1.,z,z.bool())


def fixed(point,live,cursor):
    d=point-cursor
    return limited(.25*d)*((d.norm(dim=-1)>.5)&live)[:,None]


def teach(labels,body,prev):
    # Endpoint-constrained quintic, including current velocity when
    # replanning. A small catch-up error is measured on actual states.
    centre,current=labels.centre,body.cursor
    dist=(centre-current).norm(dim=-1)
    new=(~prev.present)|(prev.centre!=centre).any(-1)
    new=new|((prev.step>=prev.duration)&(dist>2.))
    start=torch.where(new[:,None],current,prev.start)
    velocity=torch.where(new[:,None],body.displacement,prev.initial)
    total=torch.maximum(7.5+5.*torch.log2(1.+dist/labels.width),1.875*dist/(CAP*.92)).ceil()
    duration=torch.where(new,total,prev.duration)
    step=torch.where(new,torch.zeros_like(prev.step),prev.step)
    u=((step+1.)/duration).clamp(0.,1.)[:,None]
    v=velocity*duration[:,None]
    p=u**3*(10.+u*(-15.+u*6.))
    a=u+u**3*(-6.+u*(8.-3.*u))
    wanted=start+p*(centre-start)+a*v
    tv=limited(wanted-current)
    enabled=labels.present & (dist>.4)
    tv=tv*enabled[:,None]
    return TeacherState(centre,start,velocity,duration,step+1,labels.present),tv,enabled


def replace_body(b,velocity):
    xy=(b.cursor+velocity).clamp(1.,126.)
    return Body(xy,xy-b.cursor,b.buttons,b.keys,b.residual*0.)

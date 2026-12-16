"""R3O. A selected goal stays charged during movement on a blank canvas."""
from typing import NamedTuple
from pathlib import Path
import sys

import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from ink_world import SIDE,SIZE,STEPS,TOUCH,STOP

CODE="R3O"
TAGS=tuple(f+"PE"+s for s in "123" for f in "CG")
WIDTHS=dict(C=(104,72),G=(68,64))
PATCH=49
COUNT=3*PATCH+8


class Hand(NamedTuple):
    ink: torch.Tensor
    blue: torch.Tensor
    own: torch.Tensor
    xy: torch.Tensor
    last: torch.Tensor
    pressure: torch.Tensor
    running: torch.Tensor


def prepare(photo,cursor):
    n=len(photo)
    new=torch.ones(n,device=photo.device,dtype=torch.bool)
    goal,spot=photo.unbind(1)
    return Hand(goal.reshape(n,-1).clone(),spot.reshape(n,-1).clone(),
                goal.new_zeros(n,SIZE),cursor.clone(),torch.zeros_like(cursor),~new,new)


def center(blue,coordinates):
    # A coarse relative direction from the retina. No endpoint sensor.
    mass=blue.sum(-1,keepdim=True)
    xy=(blue @ coordinates)/mass.clamp_min(.01)
    return xy.round(),mass.clamp(0.,1.)


def window(pos,offsets):
    view=pos[:,None]+offsets
    inside=(view>=0).all(-1)&(view<SIDE).all(-1)
    x,y=view.clamp(0,SIDE-1).unbind(-1)
    return y*SIDE+x,inside


def evidence(target,past,position,prev,down,anchor,strength):
    # Vision of the internal goal and of the marks left so far, with
    # opposite currents for missing and extra ink.
    error=anchor-position
    return torch.cat([target,past,target-past,prev.float(),down[:,None].float(),
                      error.sign(),(error*.25).clamp(-1.,1.),strength],1)


class Stylus(nn.Module):
    def __init__(self,family):
        super().__init__()
        w,h=WIDTHS[family]
        self.sense=Unit(family,COUNT,w)
        self.drive=Unit(family,w,h)
        self.action=nn.Linear(h,10)
        self.register_buffer("steps",torch.tensor(STEPS+((0,0),(0,0))))
        self.register_buffer("grid",torch.tensor([(x,y) for y in range(SIDE) for x in range(SIDE)]).float())
        self.register_buffer("delta",torch.tensor([(x,y) for y in range(-3,4) for x in range(-3,4)]))

    def forward(self,x):
        return self.action(self.drive(self.sense(x)))

    def observe(self,st):
        xy,mass=center(st.blue,self.grid)
        address,ok=window(st.xy,self.delta)
        target=st.ink.gather(1,address)*ok
        visited=st.own.gather(1,address)*ok
        return evidence(target,visited,st.xy,st.last,st.pressure,xy,mass)

    def step(self,st):
        decision=self(self.observe(st)).argmax(-1)
        code=torch.where(st.running,decision,STOP)
        active=code.ne(STOP)
        down=(st.pressure | code.eq(TOUCH)) & active
        motion=self.steps.index_select(0,code)
        cursor=(st.xy+motion).clamp(0,SIDE-1)
        p=(cursor[:,0]+SIDE*cursor[:,1])[:,None]
        seen=st.own.scatter(1,p,torch.maximum(st.own.gather(1,p),down.float()[:,None]))
        return code,Hand(st.ink,st.blue,seen,cursor,cursor-st.xy,down,active)

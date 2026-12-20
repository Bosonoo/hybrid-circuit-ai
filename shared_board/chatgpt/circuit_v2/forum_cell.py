"""FORUM. Drive and conductance modulation in the existing visual transition.

The old regional (or comparison GRU) voltages and cursor do not come from a
teacher. They are the live outputs of the frozen part of this transition.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from compass_cell import image,bind
from district_world import vision

GROUPS=4
FAST=12
SLOW=8
BLOCK=FAST+SLOW
WIDTH=BLOCK*GROUPS
FEATURE=20+15+6+6
KINDS=("local","shared")
ENGINE=6834901
MIX=[[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]


def taps(light,v,answer):
    # Group 1 sees the leftmost retinal patch, group 2 the next
    # and group 3 the third. Group 4 sees mean light in the two buttons.
    shape=light.shape[:-1]+(4,)
    if v.size(-1)==39:
        sector=F.pad(F.pad(v,(0,1)).reshape(*shape,10),(0,10))
    else:
        assert v.size(-1)==80
        sector=v.reshape(*shape,20)
    ink=torch.cat((light[...,:45],.5*(light[...,45:60]+light[...,60:75])),-1).reshape(*shape,15)
    body=torch.cat((light[...,75:],torch.tanh(answer)),-1)
    return torch.cat((sector,ink,body.unsqueeze(-2).expand(*shape,-1)),-1)


class Forum(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in KINDS
        self.mode=mode
        shared=torch.tensor(MIX,dtype=torch.float32)/2.
        self.register_buffer("wiring",shared if mode=="shared" else torch.eye(GROUPS))
        self.drive=nn.Parameter(torch.randn(4,FEATURE,2*BLOCK)/math.sqrt(FEATURE))
        self.echo=nn.Parameter(torch.randn(4,BLOCK,2*BLOCK)/math.sqrt(BLOCK))
        self.bias=nn.Parameter(torch.zeros(1,4,2*BLOCK))
        self.gain=nn.Linear(WIDTH,6,bias=False)
        self.register_buffer("rates",torch.tensor([-.5]*FAST+[-3.]*SLOW))
        nn.init.zeros_(self.gain.weight)

    def initial(self,n):
        z=self.bias.new_zeros
        return z(n,4,FAST),z(n,4,SLOW)

    def apply_step(self,x,state):
        fast,slow=state
        # A fixed orthogonal coupling. Either each region receives only its
        # own slow charges or a different mixture of all four groups.
        bus=torch.matmul(self.wiring,slow)
        both=torch.cat((fast,bus),-1)
        feed=torch.bmm(both.transpose(0,1),self.echo).transpose(0,1)
        proposed,gate=(x+self.bias+feed).chunk(2,-1)
        prev=torch.cat((fast,slow),-1)
        charge=torch.lerp(prev,proposed.tanh(),(gate+self.rates).sigmoid())
        return charge.split((FAST,SLOW),-1)

    def project(self,x):
        return torch.bmm(x.transpose(0,1),self.drive).transpose(0,1)

    def predict(self,state,prior):
        return prior+self.gain(torch.cat(state,-1).flatten(1))

    def sequence(self,x,prior):
        # A practice batch can project all frozen causal retinal currents
        # together. Integrate only in chronological order.
        t,n=x.shape[:2]
        supply=self.project(x.flatten(0,1)).unflatten(0,(t,n))
        state=self.initial(n)
        for u in supply.unbind():
            state=self.apply_step(u,state)
        return self.predict(state,prior),state


def sense(core,matrix,rgb,v):
    red=rgb[:,:,:,0].max((1,2))>0
    assert red.all() or not red.any()
    if red.all():
        light=torch.from_numpy(vision(rgb))
        uv=None
    else:
        light,uv=image(rgb)
    move,raw,v=core.one(light,v,matrix)
    return light,uv,move,v,raw[:,3:]


def initial(core,net,n):
    return core.initial(n),*net.initial(n),torch.zeros(n,6)


def tick(core,matrix,net,motor,rgb,state,clear=False):
    v,fast,slow,held=state
    light,uv,old,v,prior=sense(core,matrix,rgb,v)
    feature=taps(light,v,prior)
    fast,slow=net.apply_step(net.project(feature),(fast,slow))
    answer=prior if clear else net.predict((fast,slow),prior)
    if uv is None:
        return old,(v,fast,slow,torch.zeros_like(held)),None,answer
    intent=bind(held,answer,"held")
    signals=motor(light,uv,intent)
    return signals[0],(v,fast,slow,intent),signals,answer

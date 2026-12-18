"""Matched small recurrent controls. None is connected to a device."""
import math
import torch
from torch import nn
import torch.nn.functional as F


ARMS=("rc","gru","scaled")
WIDTH=24
ALPHA=.9
OFFSET=math.log(ALPHA/(1.-ALPHA))
STEP=-math.log(ALPHA)/(3.*math.log(2.))


class Beat(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        torch.manual_seed(seed)
        self.input=nn.Linear(8,3*WIDTH)
        self.history=nn.Linear(WIDTH,3*WIDTH,bias=False)
        self.read=nn.Linear(WIDTH,6)
        nn.init.zeros_(self.input.bias)
        nn.init.zeros_(self.read.bias)

    def initial(self,x):
        return x.new_zeros(len(x),WIDTH)

    def step(self,x,previous,dt):
        h=self.history(previous)
        if self.arm=="rc":
            # Three conductances to +1, -1 and 0. Closed-form RC
            # integration with currents fixed during each exposure.
            high,low,rest=F.softplus(x+h).chunk(3,-1)
            total=(high+low+rest).clamp_min(1.e-8)
            rate=STEP*total*dt
            return previous+(-torch.expm1(-rate))*((high-low)/total-previous)
        r,z,c=x.chunk(3,-1)
        hr,hz,hc=h.chunk(3,-1)
        target=torch.tanh(c+(r+hr).sigmoid()*hc)
        gate=(z+hz+OFFSET).sigmoid()
        if self.arm=="scaled":
            gate=gate.pow(dt)
        return target+(previous-target)*gate

    def forward(self,x,previous=None,clamp=False):
        h=self.initial(x) if previous is None else previous
        dt=x[:,:,:1]+1.
        if clamp:
            dt=torch.ones_like(dt)
        out=[]
        # The linear input projection is pointwise in time. Nothing from
        # a later exposure can modify an earlier one.
        for values,duration in zip(self.input(x).unbind(1),dt.unbind(1),strict=True):
            h=self.step(values,h,duration)
            out.append(h)
        return self.read(torch.stack(out,1)),h

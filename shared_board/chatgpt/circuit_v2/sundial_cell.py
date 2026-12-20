"""Shared schedule, equal rows, identical trainable projection sizes."""
import math
import torch
from torch import nn

WIDTH=32
DIM=10
OUT=20
ARMS=("gru","elapsed","real","event","orbit","turn")
RATE=math.log(9.)
OMEGA=(0.,.013,.025,.047,.079,.115,.177,.255)


class Cell(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.input=nn.Linear(DIM,3*WIDTH)
        self.history=nn.Linear(WIDTH,3*WIDTH,bias=False)
        self.read=nn.Linear(WIDTH,OUT)
        nn.init.zeros_(self.input.bias)
        nn.init.zeros_(self.read.bias)
        self.register_buffer("freq",torch.tensor(OMEGA*2))
        self.register_buffer("local",torch.arange(WIDTH//2)>=WIDTH//4)

    def initial(self,x):
        return x.new_zeros(len(x),WIDTH)

    def tick(self,q,v,dt):
        a,b,c=v.chunk(3,-1)
        r,z,u=self.history(q).chunk(3,-1)
        gate=(a+r).sigmoid()
        drive=torch.tanh(c+gate*u)
        rate=b+z+RATE
        if self.arm in ("gru","elapsed"):
            keep=rate.sigmoid()
            if self.arm=="elapsed":
                keep=keep.pow(dt)
            return keep*q+(1.-keep)*drive
        # A nonnegative rate shared by two real conductances. One half
        # optionally advances on a learnt fraction of a nominal exposure.
        speed=rate.view(len(q),-1,2).mean(2)
        delta=dt.expand_as(speed)
        if self.arm in ("turn","event"):
            jump=gate.view(len(q),-1,2).mean(2)
            delta=torch.where(self.local,jump,delta)
        keep=torch.exp(-torch.nn.functional.softplus(-speed)*delta)
        x,y=q.view(len(q),-1,2).unbind(-1)
        if self.arm in ("orbit","turn"):
            angle=delta*self.freq
            cs=angle.cos()
            sn=angle.sin()
            x,y=x*cs-y*sn,x*sn+y*cs
        old=torch.stack((x,y),-1)
        value=drive.view_as(old)
        return (keep[...,None]*old+(1.-keep[...,None])*value).flatten(1)

    def forward(self,x,state=None):
        q=self.initial(x) if state is None else state
        frames=[]
        # Project one visible frame at a time, with no look-ahead.
        for u,t in zip(self.input(x).unbind(1),x[:,:,:1].unbind(1),strict=True):
            q=self.tick(q,u,t+1.)
            frames.append(q)
        return self.read(torch.stack(frames,1)),q

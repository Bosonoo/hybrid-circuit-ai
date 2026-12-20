"""CARAVAN. A three-stage gated line within the optical transition.

Each clock reads the earlier activities. The serial condition changes only
the driving currents of two rows. No state is allocated by word or caption.
"""
import numpy as np
import torch
from torch import nn
from bookplate_cell import LIGHT, H, optical, last_voltage, line
from frieze_cell import SLOTS, COUNT

WIDTH=96
RULES=("parallel","serial")


class Plan(nn.Module):
    def __init__(self):
        super().__init__()
        self.coil=nn.Linear(LIGHT,WIDTH)
        self.open=nn.Linear(WIDTH,5)
        self.do=nn.Linear(WIDTH,2)
        self.actor=nn.Linear(WIDTH,6)
        self.site=nn.Linear(WIDTH,6)

    def zero(self,x):
        return x.new_zeros(len(x),5,WIDTH)

    @staticmethod
    def step(value,gates,prior,rule):
        if rule=="serial":
            incoming=torch.cat([value[:,None].expand(-1,3,-1),prior[:,2:4]],dim=1)
        else:
            assert rule=="parallel"
            incoming=value[:,None].expand_as(prior)
        return prior+gates.unsqueeze(-1)*(incoming-prior)

    def receive(self,x,mask,rule,prior=None):
        val=torch.tanh(self.coil(x))
        g=torch.sigmoid(self.open(val))*mask.unsqueeze(-1)
        if prior is None:
            prior=self.zero(x)
        for current,gate in zip(val.unbind(1),g.unbind(1)):
            prior=self.step(current,gate,prior,rule)
        return prior

    def forward(self,x,mask,rule,prior=None):
        q=self.receive(x,mask,rule,prior)
        return self.do(q[:,0]),self.actor(q[:,1]),self.site(q[:,[4,3,2]])


def mask_context(signal):
    return torch.cat((signal[...,:H],torch.zeros_like(signal[...,H:H+H]),signal[...,2*H:]),-1)


def read(actor,pixels):
    message=line(actor.w,pixels,20)
    if message is None or not len(message):
        return (),message
    return (0,1,*actor.port.encode(message),3),message


def signals(actor,x):
    net=actor.net.net
    v,tail=last_voltage(net,x,net.initial(len(x)))
    return optical(net,actor.net.reader.shape,x,v,"live"),tail


def decision(levels):
    a,b,c=levels
    return torch.cat((a.argmax(-1,keepdim=True),b.argmax(-1,keepdim=True),c.argmax(-1)),1)


def projection(result):
    # The paper always has three panels with two independent charges.
    # The same traveler contact persists. The drawing driving current has no ink coordinates.
    if result[0]==0:
        return None
    v=np.zeros((SLOTS,COUNT),np.float32)
    v[::2,result[1]]=1.
    v[1::2,6:]=np.eye(6,dtype=np.float32)[list(result[2:])]
    return v


def observe(actor,cell,pixels,rule,cut=False):
    tokens,raw=read(actor,pixels)
    if not tokens:
        return (0,0,0,0,0),(),None,raw
    x=torch.tensor([tokens])
    charge,language=signals(actor,x)
    if cut:
        charge=mask_context(charge)
    h=cell.receive(charge,x>=8,rule)
    choice=(cell.do(h[:,0]),cell.actor(h[:,1]),cell.site(h[:,[4,3,2]]))
    selection=tuple(decision(choice)[0].tolist())
    return selection,language,h,raw

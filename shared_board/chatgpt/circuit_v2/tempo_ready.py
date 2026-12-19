"""Observer-independent contact proposals from fitted voltages and rising edges."""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
import chime as c


class Activity(NamedTuple):
    charge: torch.Tensor
    high: torch.Tensor


def contact(clock,presence,previous):
    assert clock.shape==presence.shape and clock.shape[-1]==2
    level=(presence>=.5)&(clock<=0.)
    prior=torch.cat((previous[:,None],level[:,:-1]),1)
    return level&~prior,level[:,-1]


class Alert(nn.Module):
    def __init__(self,bank,native=False,supervised=True):
        super().__init__()
        self.bank=bank
        self.native=native
        self.supervised=supervised
        self.register_buffer("learned",torch.zeros(c.WIDTH+1,2,dtype=torch.float64))

    def initial(self,x):
        return Activity(self.bank.initial(x),torch.zeros(len(x),2,dtype=torch.bool,device=x.device))

    def read(self,z):
        if self.native:
            return self.bank.trained.read(z)
        w=self.bank.readout
        return F.linear(z.double(),w[:-1].T,w[-1])

    def sense(self,z):
        return F.linear(z.double(),self.learned[:-1].T,self.learned[-1]).clamp(0.,1.)

    def fire(self,out,seen,last):
        power=seen if self.supervised else torch.ones_like(seen)
        return contact(out[:,:,1:3],power,last)

    def forward(self,x,state=None):
        if state is None:
            state=self.initial(x)
        z,charge=self.bank.channels(x,state.charge)
        result=self.read(z)
        signal=self.sense(z)
        actions,high=self.fire(result,signal,state.high)
        return result,actions,Activity(charge,high)


class Fit(c.Statistics):
    """Use precisely the CHIME centred and scaled ridge procedure."""
    def add(self,x,valid):
        z=F.pad(x.flatten(0,1).double(),(0,1),value=1.)
        y=valid.flatten(0,1).double()
        self.gram[0]+=z.T @ z
        self.value[:2]+=y.T @ z

    def weights(self):
        self.gram[1:]=self.gram[0].clone()
        return super().solve()[:,:2].contiguous()

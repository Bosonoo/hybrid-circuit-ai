"""One timing connection on the same motion enable terminal.

The only extra current is derived from the age and freshness of the
delivered frame. No device command, actuator or state is overwritten.
"""
import torch
from torch import nn
from analog import Direct40
from chipview import Hush


def delayed(age,fresh):
    return ((age-.08)/.04).clamp(0.,1.)*(~fresh).float()


def adjust(drives,feature,gain):
    before=drives[:,4]
    correction=feature*gain
    candidate=(torch.logit(before,eps=1.e-6)+correction).sigmoid()
    level=torch.where(correction==0.,before,candidate)
    return torch.cat((drives[:,:4],level[:,None]),1)


class Timing:
    def __init__(self,seed):
        super().__init__(seed)
        self.persistence=nn.Parameter(torch.zeros(1),requires_grad=False)

    def observe_drive(self,obs,st,text=None,valid=None,cut=False):
        y,new,p=super().tick(obs,st,text,valid,cut)
        charge=delayed(obs.age,obs.fresh)
        levels=adjust(y.drives,charge,self.persistence)
        out=y if cut else y._replace(drives=levels)
        return out,new,p,y.drives[:,4]

    def tick(self,obs,st,text=None,valid=None,cut=False):
        return self.observe_drive(obs,st,text,valid,cut)[:3]


class Afterimage(Timing,Hush):
    """The timing adjustment to Hush, with the same original memory."""


class Studio40(Timing,Direct40):
    """No tuning. The same connection with the longer-lived colour store."""

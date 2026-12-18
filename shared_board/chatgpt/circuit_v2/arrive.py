"""Couple the hand's own displacement error to its rising pressure rail."""
import torch
from torch import nn
from desk import currents
from duet import D,clock
from house import LENGTH
from related import Related
from steady import regulate


def offset(net,live):
    # This is the same path oscillator and the same integral as in
    # Two.current. No shape ID or start coordinate is available here.
    rail=live.slow.flatten(1)
    at=rail[:,D+5:D+6]
    actual=rail[:,D+3:D+5]
    weights=net.form(live.arm.features).reshape(len(at),LENGTH,4)
    planned=(clock(at,net.spectrum)[:,:,None]*weights[:,:,:2]).sum(1)
    return planned-actual


def confidence(error,coeff):
    return (coeff[0]+coeff[1]*error.norm(dim=1,keepdim=True)).sigmoid()


class Arrive(Related):
    def __init__(self,seed):
        super().__init__(seed)
        self.arrival=nn.Parameter(torch.zeros(2),requires_grad=False)

    def arrival_error(self,live):
        return offset(self,live)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,live,packet=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,live,packet
        level=confidence(self.arrival_error(live),self.arrival)
        active=(st.arm.routing>.5)&(currents(live)[5]>.5)
        pressure=regulate(obs.buttons,y.pressure,level,active)
        return y._replace(pressure=pressure),live,packet

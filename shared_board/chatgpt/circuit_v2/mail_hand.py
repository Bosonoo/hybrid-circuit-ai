"""Use a physical completion receipt to route the same focus voltages back."""
import torch
from torch import nn

from dial import contacts,spatial,switch,voltage,SIDE
from pending import evidence
from seam import Dock


BOTTOM=128-SIDE


def ready(obs,st):
    # These are existing internal currents. The application cannot supply
    # the mode, a completed flag, a destination, a clock or a desired key.
    _,verified,_,_=evidence(obs,st)
    return verified&(st.pause.report>.5)&(st.pause.used[:,:1]>.5)&(
        st.pause.pending<.5)&~obs.buttons.bool().any(1,keepdim=True)


class Mail(Dock):
    mute_mail=False

    def __init__(self,seed):
        super().__init__(seed)
        self.inbox=nn.Parameter(torch.zeros(1,1,11,11),requires_grad=False)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,live,p=super().tick(obs,st,text,valid,cut)
        if cut or self.mute_mail:
            return y,live,p
        light=obs.pixels
        wide=light.shape[-1]!=128
        if wide:
            light=self.patch(light,live.lens[:,:6])
        icon,rim=contacts(light[:,:,BOTTOM:],self.inbox)
        currents=voltage(spatial(icon,rim),self.dial)
        allow=ready(obs._replace(pixels=light),st)
        if wide:
            allow=allow&(live.lens[:,5:6]>.5)
        fingers=switch(y.keys,currents,allow,obs.keys)
        return y._replace(keys=fingers),live,p

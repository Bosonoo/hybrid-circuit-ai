"""Two direct optical contacts. There is no auxiliary learned state or target input."""
import torch
from torch import nn

from draft import contacts
from page import header
from tight_wave import Tight
from weave import M
from word_contact import identify,unpack


class Hue(Tight):
    def __init__(self,seed):
        super().__init__(seed)
        self.pigment=nn.Linear(6144,1,bias=False)
        self.subject=nn.Linear(M-1,1,bias=False)
        for layer in (self.pigment,self.subject):
            nn.init.zeros_(layer.weight)
            layer.requires_grad_(False)
        self.no_hue=False

    def bias(self,st):
        x,_,_,ready,_=unpack(st.retina)
        value=self.pigment(st.charges.links.flatten(1)-.5)
        word=self.subject(contacts(x))
        return value,word,ready

    def spectral(self,obs,st):
        value,word,ready=self.bias(st)
        rgb=obs.pixels
        enabled=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]&obs.fresh[:,None]
        gain=((word-.6)*5.).clamp(0.,1.)*enabled*ready
        red,green,blue=rgb.unbind(1)
        axis=red-blue
        keep=((value[:,:,None]*axis.sign()-.5)*3.).clamp(0.,1.)
        delta=.5*axis*gain[:,:,None]*(1.-keep)
        return torch.stack((red-delta,green,blue+delta),1)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if not (cut or self.no_hue):
            obs=obs._replace(pixels=self.spectral(obs,st))
        return super().tick(obs,st,text,valid,cut)

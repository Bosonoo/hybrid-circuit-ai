"""Reduce competition with a visible focus strip while painting.

The application and cursor are unmodified. The same observed pixels still
supply the focus keys. This intervention assumes a marked, fixed-size tray.
"""
import torch
from dial import contacts,spatial,switch,voltage
from mail_hand import BOTTOM,Mail,ready
from pending import evidence
from seam import Dock


def isolate(obs,verified,rim):
    light=obs.pixels
    assert light.shape[-2:]==(128,128)
    present=verified&(rim.amax(1,keepdim=True)>.5)
    x,y=obs.cursor.round().long().unbind(1)
    axis=torch.arange(128,device=x.device)
    keep=(axis[None,:]-x[:,None]).abs()<=1
    hand=(axis[BOTTOM:][None,:]-y[:,None]).abs()<=1
    hide=present[:,:,None,None]&~(hand[:,:,None]&keep[:,None,:])[:,None]
    paper=light[:,:,:1,76:77]
    lower=torch.where(hide,paper,light[:,:,BOTTOM:])
    return obs._replace(pixels=torch.cat((light[:,:,:BOTTOM],lower),2))


class Visor(Mail):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        if cut or obs.pixels.shape[-1]!=128:
            return super().tick(obs,st,text,valid,cut)
        icon,rim=contacts(obs.pixels[:,:,BOTTOM:],self.inbox)
        _,seen,_,_=evidence(obs,st)
        y,live,p=Dock.tick(self,isolate(obs,seen,rim),st,text,valid,cut)
        if self.mute_mail:
            return y,live,p
        levels=voltage(spatial(icon,rim),self.dial)
        keys=switch(y.keys,levels,ready(obs,st),obs.keys)
        return y._replace(keys=keys),live,p

"""A learned optical check on the existing second-paint search.

The match is measured in the same aperture as the search. It can only
reduce prior confirmation. A proposed location never leaves this layer.
"""
import torch
from torch import nn
from mature import RecentSpeed


def field(rgb,colour):
    delta=rgb-colour[:,:,None,None]
    return ((.10-delta.square().sum(1).sqrt())/.06).clamp(0.,1.)


def moments(response,cursor):
    # Bands are in screen coordinates. Each is the sum of the same
    # measured activity, with a three-pixel cursor occlusion removed.
    x=torch.arange(10,74,device=response.device,dtype=response.dtype)
    y=torch.arange(16,device=response.device,dtype=response.dtype)
    cx=(x-cursor[:,0,None].round()).abs()<=1
    cy=(y-cursor[:,1,None].round()).abs()<=1
    light=response.masked_fill(cy[:,:,None]&cx[:,None,:],0.)
    col=light.sum(1)
    row=light.sum(2)
    total=col.sum(1,keepdim=True)
    norm=total.clamp_min(1.)
    def spread(contact,axis):
        mean=(axis*contact).sum(1,keepdim=True)/norm
        return ((axis-mean).square()*contact).sum(1,keepdim=True)/norm
    radius=(spread(row,y)+spread(col,x))/64.
    return torch.cat((torch.ones_like(total),total/(4.+total),radius.clamp_max(2.)),1)


def attenuate(q,level):
    proposing=(q.pending>.5)&(q.talk.consent>.5)&(q.receipt<.5)
    blocked=proposing&(q.checked>.5)&(level<.5)
    return q._replace(checked=q.checked*~blocked)


class Competition:
    def __init__(self,seed):
        super().__init__(seed)
        self.isolated=nn.Parameter(torch.zeros(3,1),requires_grad=False)

    def confidence(self,obs,st):
        pixels=obs.pixels[:,:,:16,10:74]
        response=field(pixels,st.pause.talk.offer[:,1:])
        return (moments(response,obs.cursor) @ self.isolated).sigmoid()

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if not cut:
            level=self.confidence(obs,st)
            st=st._replace(pause=attenuate(st.pause,level))
        return super().tick(obs,st,text,valid,cut)


class Unique(Competition,RecentSpeed):
    """MATURE with a single 3-coefficient contact."""

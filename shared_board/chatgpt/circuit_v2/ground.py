"""Predict the broad paper surface while leaving the hand's light intact.

The change is restricted to the coarse window currents. The observed
image is not modified, including pigment, receipt and cursor feedback.
"""
import torch
from torch import nn
from torch.nn import functional as F
from afterimage import Studio40
from chipview import Hush
from paint_proof import sample


def effect(rgb,goal):
    # The UI already displays its selected paint at this aperture. It
    # does not label the pixels that were made with that paint.
    _,agrees=sample(rgb,goal)
    colour=rgb[:,:,6:12,108:120].mean((2,3))
    field=rgb[:,:,16:]
    match=(field-colour[:,:,None,None]).abs().amax(1)
    same=((.05-match)*25.).clamp(0.,1.)*agrees[:,:,None]
    green=field[:,1]
    neutral=green.mean((1,2),keepdim=True)
    return F.pad((neutral-green)*same,(0,0,16,0))


def adapted(rgb,shift,gain):
    return torch.stack((rgb[:,0],rgb[:,1]+gain*shift,rgb[:,2]),1)


class Surface:
    def __init__(self,seed):
        super().__init__(seed)
        self.paper=nn.Parameter(torch.zeros(1),requires_grad=False)

    def attend(self,obs,st):
        shift=effect(obs.pixels,self.predict(st))
        rough=adapted(obs.pixels,shift,self.paper)
        current,live=super().attend(obs._replace(pixels=rough),st)
        return current._replace(pixels=obs.pixels),live


class Ground(Surface,Hush):
    """The isolated sheet hypothesis. Original personal and timing contracts."""


class Easel(Surface,Studio40):
    """Combine the same trained coefficient with the tested memory and clock."""

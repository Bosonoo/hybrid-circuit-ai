"""Two different optical changes for competition on wide coloured samples.

These are alternatives. Both share the complete Gallery transition and
update its one state. The simulator sees unfiltered motor outputs.
"""
import torch
from torch import nn
from torch.nn import functional as F

from actuator import FEATURES
from desk import DeskEye
from house import Gallery


def opposition(peaks):
    xy=peaks[:,:,:2]
    d=(xy[:,:,None]-xy[:,None,:]).abs().amax(-1)
    colour=(peaks[:,:,3]-peaks[:,:,5]).abs()
    weaker=torch.minimum(colour[:,:,None],colour[:,None,:])
    return ((weaker*(d>12.)).amax((1,2))/.008).clamp_max(1.)


class SpreadEye(DeskEye):
    def sample(self,obs,prev):
        packet,live=super().sample(obs,prev)
        raw=packet.optical.clone()
        rival=torch.maximum(raw[:,23].clone(),opposition(live.peaks))
        patch=packet.local[:,5,0].flatten(1)
        gain=((patch-patch.mean(1,keepdim=True)).abs().amax(1)*3.4).clamp(0.,1.)
        raw[:,23]=rival
        raw[:,32+64+23]=rival*gain
        raw[:,32+FEATURES+15]=rival
        return packet._replace(optical=raw),live


class Spread(Gallery):
    def __init__(self,seed):
        super().__init__(seed)
        trace=self.retina.trace
        self.retina=SpreadEye()
        self.retina.trace=trace


def energy(rgb):
    level=F.avg_pool2d(rgb[:,:1,:16,16:32],4).flatten(1)
    centered=level-level.mean(1,keepdim=True)
    return F.normalize(centered,dim=1,eps=.0001),centered.square().mean(1)


def cancel(rgb,inhibit):
    red,green,blue=rgb.unbind(1)
    neutral=.5*(red+blue)
    mask=inhibit[:,None,None]
    return torch.stack((torch.where(mask,neutral,red),green,torch.where(mask,neutral,blue)),1)


class Hush(Gallery):
    def __init__(self,seed):
        super().__init__(seed)
        self.inhibit=nn.Parameter(torch.zeros(16),requires_grad=False)

    def quiet(self,rgb):
        levels,power=energy(rgb)
        match=(levels @ self.inhibit).square()
        return (match>.75)&(power>=.02**2)

    def spectral(self,obs,st):
        # Only the stimulus for motion changes. Assent reads the sample
        # from the original RGB observation, before this projection.
        light=super().spectral(obs,st)
        return cancel(light,self.quiet(obs.pixels))

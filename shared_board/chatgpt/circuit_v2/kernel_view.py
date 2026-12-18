"""Filter-sensitive light response ahead of the same scanner and hand.

One set of electrical contacts interpolates between two inverse filters.
The intensity and polarity of the measured graphic are not task labels.
"""
import torch
from torch import nn
from focal import nominal,project,raw_area,MAX_SIDE,NATIVE,TAPS
from quiet_ink import QuietInk


def profile(samples):
    x=samples.flatten(1)
    level=x-x.mean(1,keepdim=True)
    return level/level.norm(dim=1,keepdim=True).clamp_min(1.e-6)


def observe(raw,side):
    # The printed registration mark always starts one side from the left.
    # Use just the 16 square interior, clear of shadows outside the mark.
    v=torch.arange(16,device=raw.device)[None]+(side[:,None]-16)//2
    index=(v[:,None,:]+side[:,None,None]+MAX_SIDE*v[:,:,None]).flatten(1)
    values=raw.mean(1).flatten(1).gather(1,index)
    return profile(values)


def strength(x,reference):
    first,second=reference.unbind(1)
    sign=((x*first).sum(1,keepdim=True)<0)
    light=torch.where(sign,-x,x)
    direction=second-first
    fraction=((light-first)*direction).sum(1)/direction.square().sum(1).clamp_min(1.e-7)
    return fraction.clamp(0.,1.)


class Kernel(QuietInk):
    def __init__(self,seed):
        super().__init__(seed)
        self.curved=nn.Parameter(torch.zeros(2,NATIVE,TAPS),requires_grad=False)
        self.profiles=nn.Parameter(torch.zeros(2,2,256),requires_grad=False)

    def sample(self,raw,side,peak):
        band=(side==24).long()
        pressure=strength(observe(raw,side),self.profiles.index_select(0,band))
        current=pressure[:,None,None]
        primary=self.remap.index_select(0,band)
        taps=primary+current*(self.curved.index_select(0,band)-primary)
        select=self.offsets.index_select(0,band)
        bypass=nominal(raw,side)
        sharp,blur=self.levels.index_select(0,band).unbind(1)
        estimate=((sharp-peak)/(sharp-blur).clamp_min(1.e-5)).clamp(0.,1.)
        gain=((estimate-.1)/.8).clamp(0.,1.)*(side>16)
        x=project(raw,select,taps)
        y=project(x.transpose(2,3),select,taps).transpose(2,3).clamp(0.,1.)
        return bypass+gain[:,None,None,None]*(y-bypass),pressure,gain

    def patch(self,pixels,view):
        side=view[:,2].long().clamp(16,24)
        return self.sample(raw_area(pixels,view),side,view[:,3])[0]

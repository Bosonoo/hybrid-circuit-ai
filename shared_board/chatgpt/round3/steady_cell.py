"""R3DC. An always-driven field with bounded transfer and no decision latch."""
from pathlib import Path
import sys

import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from flood_cell import sides,size,objective

CODE="R3DC"
TAGS=tuple(f+k+s for s in "123" for f in "CG" for k in "SA")


class Steady(nn.Module):
    """Positive scalar voltage. No tick count, previous picture or change signal."""
    def __init__(self,family,rule):
        super().__init__()
        n=35 if family=="C" else 11
        self.rule=rule
        self.photo=Unit(family,3,n)
        self.terminals=nn.Linear(n,3)
        self.threshold=nn.Parameter(torch.tensor(-7.))
        self.scale=nn.Parameter(torch.tensor(2.5))

    def opto(self,rgb):
        u,v,w=self.terminals(self.photo(2.*rgb-1.)).chunk(3,-1)
        source=torch.sigmoid(u-9.)
        k=.94*torch.sigmoid(v+2.)
        rate=.9+.1*torch.sigmoid(w)
        return source,k,rate

    def initial(self,rgb):
        return torch.zeros_like(rgb[...,:1])

    def step(self,controls,previous,mode=None):
        x,k,a=controls
        rule=self.rule if mode is None else mode
        if rule=="cut":
            m=torch.zeros_like(previous)
        else:
            near=torch.stack(sides(previous),0)
            m=near.amax(0) if rule=="S" else near.mean(0)
        equilibrium=torch.maximum(x,k*m)
        return torch.lerp(previous,equilibrium,a)

    def direction(self,controls,voltage):
        source=controls[0]
        rival=self.threshold+torch.zeros_like(source)
        sense=lambda x:x.clamp_min(1.e-18).log()
        return self.scale.clamp(-2.,5.).exp()*torch.cat(
           (*sides(sense(voltage),-50.),sense(source),rival),-1)

    def forward(self,rgb,ticks):
        drive=self.opto(rgb)
        voltage=self.initial(rgb)
        for _ in range(ticks):
            voltage=self.step(drive,voltage)
        return self.direction(drive,voltage)

"""A bounded, learned colour-change contact for the speaking wires."""
import torch
from torch import nn
from compare_voice import Comparison


class Opponent:
    def __init__(self):
        super().__init__()
        self.axis=nn.Parameter(torch.full((3,),1./3.))

    def unit(self):
        a=self.axis.abs()
        return a/a.sum().clamp_min(1.e-6)

    def pulse(self,difference):
        x=(difference[:,1:]*self.unit()).sum(1,keepdim=True)
        signed=3.*torch.tanh(3.*x)
        return torch.cat((difference[:,:1],signed.relu(),(-signed).relu(),signed.abs()),1)

    def forward(self,v,role,rgb,feedback,difference):
        return super().forward(v,role,rgb,feedback,self.pulse(difference))


class Axis(Opponent,Comparison):
    pass

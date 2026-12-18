"""One clocked current population inside the visual key transition.

At a speaking onset conduct from a communicative current and a measured
spectrum. Thereafter only an actual new key can advance the population.
No token buffer, answer text, other language model or external decoder.
"""
import torch
from torch import nn
import torch.nn.functional as F
from core import VOCAB


NEURONS=96


class Voice(nn.Module):
    def __init__(self):
        super().__init__()
        self.links=nn.Linear(NEURONS+VOCAB+5,2*NEURONS)
        self.outlet=nn.Linear(NEURONS,VOCAB)

    def forward(self,voltage,role,rgb,back):
        # Positive source and drain conductances with a bounded equilibrium.
        x=torch.cat((voltage,2.*role,4.*(rgb-.5),3.*back),1)
        high,low=F.softplus(self.links(x)).chunk(2,1)
        rate=high+low+1.e-5
        target=(high-low)/rate
        return voltage+(target-voltage)*(-torch.expm1(-rate))

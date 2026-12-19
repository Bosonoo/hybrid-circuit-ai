"""Translation-tolerant connection over the ending trace of ACCORD."""
import torch
from torch import nn
from torch.nn import functional as F
import accord
from trail_memory import CELLS,WIRES,FEATURES


PENALTY=.001
MARGIN=.25
LAGS=(1,2)
COUNT=len(LAGS)*WIRES**2
BASE=FEATURES+WIRES


def features(x):
    """Ordered lagged products. No strings, positions from a teacher or tags."""
    trace=x[:,:FEATURES].reshape(-1,CELLS,WIRES)
    gram=[trace[:,:-k].transpose(1,2).bmm(trace[:,k:]).flatten(1) for k in LAGS]
    return F.normalize(torch.cat(gram,1),dim=1,eps=1.e-6)


def support(base,new,x,margin):
    # No post-closure pulse leaves the existing prefix detector untouched.
    active=x[:,:FEATURES].abs().amax(1,keepdim=True)>0.
    return torch.where(active,new-margin,base)


class Decision(nn.Linear):
    def __init__(self):
        super().__init__(BASE,1)
        self.coupling=nn.Parameter(torch.zeros(1,COUNT))

    def forward(self,x):
        original=super().forward(x)
        change=F.linear(features(x),self.coupling)
        return support(original,change,x,MARGIN)


class Sift(accord.Accord):
    def __init__(self,seed):
        super().__init__(seed)
        self.core.preference=Decision()

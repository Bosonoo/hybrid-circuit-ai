"""V2SIFT R. A fixed time constant on ordered products of the existing contacts."""
import torch
from torch.nn import functional as F
import sift as s


HALF=8.


def newer(x):
    trace=x[:,:s.FEATURES].reshape(-1,s.CELLS,s.WIRES)
    level=2.**(-torch.arange(s.CELLS,dtype=x.dtype,device=x.device)/HALF)
    scaled=trace*level[None,:,None]
    pairs=[scaled[:,:-k].transpose(1,2).bmm(trace[:,k:]).flatten(1) for k in s.LAGS]
    return F.normalize(torch.cat(pairs,1),dim=1,eps=1.e-6)


class RecentDecision(s.Decision):
    def forward(self,x):
        original=F.linear(x,self.weight,self.bias)
        return s.support(original,F.linear(newer(x),self.coupling),x,s.MARGIN)


class Recent(s.Sift):
    def __init__(self,seed):
        super().__init__(seed)
        self.core.preference=RecentDecision()

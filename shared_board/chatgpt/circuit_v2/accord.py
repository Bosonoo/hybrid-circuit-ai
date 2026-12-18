"""A learned support region on the onset currents. No extra recurrent state."""
import torch
from torch import nn
import defer_after as da
import trail_memory as z
import thread_memory as t


K=2*t.ROWS
RATIO=1.1
OFFSET=.001


def centres(items,gold,method):
    assert items.shape==(len(gold),K) and gold.min()>=0 and gold.max()<K
    stats=[]
    for k in range(K):
        group=items[gold==k]
        assert len(group)>0
        if method=="peak":
            group=group[:,k:k+1]
        center=group.double().mean(0)
        radius=(group.double()-center).norm(dim=1).max()*RATIO+OFFSET
        stats.append(torch.cat((center,radius.view(1))))
    result=torch.stack(stats).float()
    if method=="shift":
        result=result.view(2,t.ROWS,-1).roll(1,1).flatten(0,1)
    return result


class Support(nn.Linear):
    def __init__(self,method):
        super().__init__(z.FEATURES,K)
        self.peak=method=="peak"
        self.reference=nn.Parameter(torch.zeros(K,2 if self.peak else K+1))

    def supported(self,v):
        peak,who=v.max(-1)
        stats=self.reference[who]
        inside=((peak[...,None] if self.peak else v)-stats[...,:-1]).square().sum(-1)
        return inside<=stats[...,-1].square()

    def forward(self,x):
        v=super().forward(x)
        return torch.where(self.supported(v)[...,None],v,0.)


class Accord(da.After):
    method="all"

    def __init__(self,seed):
        super().__init__(seed)
        self.core.onset=Support(self.method)


class Peak(Accord):
    method="peak"


class Shift(Accord):
    method="shift"


CHOICES={"all":Accord,"peak":Peak,"shift":Shift}

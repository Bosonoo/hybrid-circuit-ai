"""Electrical choice at a new request and at each visible page change."""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn

ARMS=("rc","gru","shuffle")
WIDTH=8
LOOK=(3,4)
MORE=(37,145,95)
EARLIER=(183,79,38)
FLAG=((72,80,131),(191,137,58))
PAGE=224
STRIDE=176


def strength(y):
    peak,runner=y[:,:12].topk(2,dim=1).values.T
    return torch.stack((y[:,12],peak,runner),1)


def inputs(echo,paper,available):
    return torch.cat((strength(echo),strength(paper),available),1)


class Compass(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.gru=kind=="gru"
        self.width=12 if self.gru else 16
        self.project=nn.GRUCell(WIDTH,12)if self.gru else nn.Linear(WIDTH+16,32)
        self.route=nn.Linear(self.width,5)
        self.n=sum(p.numel()for p in self.parameters())

    def forward(self,h,x):
        if self.gru:h=self.project(x,h)
        else:
            gate,v=self.project(torch.cat((x,h),1)).chunk(2,1)
            h=h+gate.sigmoid()*(v.tanh()-h)
        return h,self.route(h)


def make(i,kind):
    assert i in (1,2,3)and kind in ARMS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1275108+i)
        return Compass(kind)


class Track(NamedTuple):
    volts:np.ndarray
    stamp:int
    target:int


def start(net):
    return Track(np.zeros(net.width,"f4"),-1,0)


def centres(rgb):
    # Addresses are measured from light again during every movement.
    def find(c):
        y,x=np.where(rgb[300:,:,0]==c[0])
        m=(rgb[y+300,x]==c).all(1)
        if m.sum()<300 or np.ptp(x[m])>32 or np.ptp(y[m])>32:return None
        return np.array([x[m].mean(),300+y[m].mean()],"f4")
    return tuple(find(c)for c in (MORE,EARLIER))


def revision(rgb):
    for j,c in enumerate(FLAG):
        if np.count_nonzero(np.all(rgb[308:323,335:465]==c,2))>1300:return j
    return -1


def step(net,t,echo,page,centres,stamp):
    u=torch.from_numpy(echo).view(1,-1)
    v=torch.from_numpy(page).view(1,-1)
    x=inputs(u,v,torch.tensor([[float(c is not None)for c in centres]]))
    h,r=net(torch.from_numpy(t.volts).view(1,-1),x)
    return Track(h[0].detach().numpy().copy(),stamp,int(r.argmax(1))),r[0].detach().softmax(0).numpy()

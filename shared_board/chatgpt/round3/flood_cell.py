"""R3FLOOD. Identical local cells, pixel drive and four nearest contacts.

No distances, nominated source or obstacle categories enter these equations.
There is no graph search, visited history or externally computed stopping flag.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from flood_world import VECTORS

CODE="R3FLOOD"
TAGS=tuple(a+b+s for s in "123" for b in "SA" for a in "CG")
WIDTH=dict(C=10,G=8)


def sides(state,pad=0.):
    h,w=state.shape[1:3]
    v=F.pad(state,(0,0,1,1,1,1),value=pad)
    return tuple(v[:,1+dy:1+dy+h,1+dx:1+dx+w] for dx,dy in VECTORS)


class Electrical(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gates=nn.Linear(2*n+3,2*n)
        self.leak=nn.Parameter(torch.full((n,),-2.))
        self.rate=nn.Parameter(torch.zeros(n))

    def forward(self,x,h):
        up,down=self.gates(torch.cat((x,h),-1)).chunk(2,-1)
        up=F.softplus(up)
        down=F.softplus(down)
        total=up+down+self.leak.sigmoid()
        amount=-torch.expm1(-total*self.rate.clamp(-3.,3.).exp())
        goal=(up-down)/total.clamp_min(1.e-6)
        return torch.lerp(h,goal,amount)


class Field(nn.Module):
    def __init__(self,family,rule):
        super().__init__()
        self.n=WIDTH[family]
        self.rule=rule
        self.dynamics=(Electrical(self.n) if family=="C" else nn.GRUCell(3+self.n,self.n))
        self.readout=nn.Linear(self.n,3)

    def initial(self,rgb):
        return rgb.new_zeros(*rgb.shape[:-1],self.n)

    def step(self,rgb,h,law=None):
        op=self.rule if law is None else law
        if op=="cut":
            m=torch.zeros_like(h)
        else:
            received=torch.stack(sides(h),0)
            m=received.amax(0) if op=="S" else received.mean(0)
        x=torch.cat((rgb*2.-1.,m),-1).view(-1,3+self.n)
        return self.dynamics(x,h.reshape(-1,self.n)).view_as(h)

    def direction(self,h):
        # The same learned bid competes from each neighbour. Two more
        # terminals are at the current location. No wire leads off-card.
        z=self.readout(h)
        toward=sides(z[...,:1],-10000.)
        return 6.*torch.cat((*toward,z[...,1:]),-1)

    def forward(self,rgb,ticks):
        h=self.initial(rgb)
        for _ in range(ticks):
            h=self.step(rgb,h)
        return self.direction(h)


def objective(q,goal,mask):
    # Any shortest next move is fine. Do not impose a tie-breaker.
    right=q.masked_fill(~goal,-1.e4)
    error=q.logsumexp(-1)-right.logsumexp(-1)
    accuracy=goal.gather(-1,q.argmax(-1,keepdim=True)).squeeze(-1)
    count=mask.sum().clamp_min(1)
    return (error*mask).sum()/count,(accuracy & mask).sum()/count


def size(net):
    return sum(p.numel() for p in net.parameters())

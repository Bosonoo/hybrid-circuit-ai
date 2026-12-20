"""Repeated sampling of a single electrical state. Inputs are the current image."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from district_world import vision

ARMS=("balanced","feedback","local","both","gru")
WIDTH=80
REGIONS=4
N=20
INPUTS=81
MOTOR=9
MID=64
CELLS=39


def graph(local,seed):
    # The source order within each region is shared by a paired set of fits.
    r=np.random.default_rng([827927,seed])
    rows=[]
    for j in range(WIDTH):
        own=j//N
        plan=(16,2,1,1) if local else (5,5,5,5)
        if local and j%2:
            plan=(16,1,1,2)
        row=[]
        for delta,take in enumerate(plan):
            region=(own+delta)%REGIONS
            candidates=r.permutation(N)+region*N
            row.extend(candidates[:take].tolist())
        assert len(set(row))==N
        rows.append(row)
    return torch.tensor(rows,dtype=torch.long)


class District(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.gru=arm=="gru"
        self.width=CELLS if self.gru else WIDTH
        if self.gru:
            self.gate=nn.GRUCell(INPUTS,CELLS)
        else:
            self.factor=float(arm in ("feedback","both"))*.85
            self.input=nn.Linear(INPUTS,WIDTH)
            self.link=nn.Parameter(torch.randn(3,WIDTH,N)/math.sqrt(N))
            self.bias=nn.Parameter(torch.zeros(3*WIDTH))
            self.register_buffer("edge",graph(arm in ("local","both"),seed))
            # Each set has exactly the same heterogeneous leak distribution.
            tau=torch.tensor([1.,3.,10.,34.]).repeat_interleave(N)
            self.register_buffer("bias_hold",-torch.expm1(1./tau).log())
        self.join=nn.Linear(self.width,MID)
        self.send=nn.Linear(MID,MOTOR)
        with torch.no_grad():
            self.send.bias[2]=-2.

    def initial(self,n):
        return self.join.weight.new_zeros(n,self.width)

    def matrix(self,cut=""):
        if self.gru:
            return None
        values=self.link
        if cut=="between":
            region=torch.arange(WIDTH,device=values.device)[:,None]//N
            values=values*(self.edge//N==region)
        dense=values.new_zeros(3,WIDTH,WIDTH)
        return dense.scatter(2,self.edge.expand(3,-1,-1),values).reshape(-1,WIDTH)

    def one(self,lights,v,w,cycles=1,cut=""):
        if self.gru:
            assert not cut
            for _ in range(cycles):
                v=self.gate(lights,v)
            out=v
        else:
            drive=torch.tanh(self.input(lights))
            if cut and cut!="between":
                assert cut in ("off0","off1","off2","off3")
                active=(torch.arange(WIDTH,device=v.device)//N!=int(cut[-1])).to(v)
                drive=drive*active
                v=v*active
            else:
                active=1.
            for _ in range(cycles):
                current=drive+self.factor*v
                retain,excite,sense=F.linear(current,w,self.bias).chunk(3,-1)
                keep=torch.sigmoid(retain+self.bias_hold)
                # Positive/negative target rails, one leaky RC integrator.
                v=(keep*v+(1.-keep)*torch.tanh(excite))*active
            out=v*torch.sigmoid(sense)
        mix=F.silu(self.join(out))
        raw=self.send(mix)
        speed=raw[:,:2].tanh()
        pressure=raw[:,2:3].sigmoid()
        return torch.cat((speed,pressure),1),raw,v

    def forward(self,rgb,v,w,cycles=1,cut=""):
        return self.one(torch.from_numpy(vision(rgb)),v,w,cycles,cut)


def build(arm,seed):
    torch.manual_seed(854063+seed)
    return District(arm,seed)


def size(net):
    return sum(x.numel() for x in net.parameters())

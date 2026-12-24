"""Owner current from the calibrated line. One voltage update per visible clause."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from secondpost_cell import lane
from towline_cases import clauses

LIMIT=10
F=512
V=24
G=16
SEED=731954
ARMS=("flat","final","ordered","gru")
TRACES=("forward","backward","forget")


def encode(lines):
    x=np.zeros((len(lines),LIMIT,F),np.uint8)
    for i,q in enumerate(lines):
        phrases=clauses(q)
        if not 0<len(phrases)<=LIMIT:raise ValueError("unrecognised line")
        for t,group in enumerate(phrases):
            for w in group:x[i,t,lane(w)]=1
            for a,b in zip(group,group[1:]):x[i,t,256+lane(a+"/"+b)]=1
    return torch.from_numpy(x)


class Current(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.gru=arm=="gru"
        self.width=G if self.gru else V
        self.stem=nn.GRUCell(F,G)if self.gru else nn.Linear(F,V*2)
        self.act=nn.Linear(self.width,3)
        self.n=sum(p.numel()for p in self.parameters())
        self.multiplies=3*G*(F+G)if self.gru else F*2*V
        assert self.n==(25491 if self.gru else 24699)

    def forward(self,x,trace="forward"):
        assert trace in TRACES
        if self.arm=="flat":x=x.amax(1,keepdim=True)
        if trace=="backward":x=x.flip((1,))
        keep=x.any(-1).bool()
        if self.arm=="final":
            j=torch.arange(x.shape[1]).expand_as(keep)
            k=j.masked_fill(~keep,-1).amax(1)
            x=x[torch.arange(len(x)),k][:,None,:]
            keep=k.ge(0)[:,None]
        x=x.float()
        state=x.new_zeros(len(x),self.width)
        if not self.gru:
            contact,rail=self.stem(x).chunk(2,-1)
            contact,rail=contact.sigmoid(),rail.tanh()
        for t in range(x.shape[1]):
            old=torch.zeros_like(state)if trace=="forget"else state
            new=self.stem(x[:,t],old)if self.gru else old+contact[:,t]*(rail[:,t]-old)
            state=torch.where(keep[:,t,None],new,state)
        return self.act(state)


def create(i,a):
    assert i in range(1,4)and a in ARMS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED+i)
        return Current(a)

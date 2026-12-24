"""REPLYFORM. A single additional voltage can withhold the next piece.

The observed post is held while speaking. Only the writer's existing
proposal or an earlier end can be chosen. A start is never supplied.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourceview_cell import meaning

SALT=638809
FEATURES=16
D=512+FEATURES
ARMS=("intent","unrelated","gru")
MODES=("old","fixed")+ARMS


def sensor(tok):
    table=np.zeros((4096,6),dtype=np.float32)
    for i in range(8,4096):
        s=tok.decode([i-8])
        body=s.lstrip()
        table[i]=(bool(s[:1].isspace()),bool(s[:1].isalpha()),bool(body[:1].isupper()),
                  bool(s[:1]in("!",".","?")),bool(s[:1]in(",",";",":")),min(1.,len(body)/8.))
    return table


class Live(NamedTuple):
    prefix:int
    boundaries:float
    capitals:float
    length:float
    periods:float


EMPTY=Live(-1,0.,0.,0.,0.)


def proposals(table,live,piece):
    assert 8<=piece<4096
    row=table[piece]
    observed=np.concatenate((table[live.prefix],row,
                 np.asarray(live[1:],dtype=np.float32)))if live.prefix>=0 else None
    next_state=Live(piece,.8*live.boundaries+row[0],.8*live.capitals+row[2],
                    .8*live.length+.2,.8*live.periods+row[3])
    return observed,next_state


def rows(table,ids):
    state=EMPTY
    out=[]
    for p in ids:
        x,state=proposals(table,state,p)
        if x is not None:out.append(x)
    return np.array(out,dtype=np.float32).reshape(-1,FEATURES)


def fixed(x):
    return np.maximum(x[:,6],np.maximum(x[:,9],x[:,10]))


class Finish(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.gru=arm=="gru"
        self.gate=nn.GRUCell(D,8)if self.gru else nn.Linear(D,24)
        self.brake=nn.Linear(8 if self.gru else 24,1)
        self.count=sum(p.numel()for p in self.parameters())
        assert self.count==(12921 if self.gru else 12721)

    def forward(self,question,step):
        x=torch.cat((question,step),1)
        assert x.size(1)==D
        z=self.gate(x)if self.gru else self.gate(x).tanh()
        return self.brake(z).flatten()


def make(i,arm):
    assert i in (1,2,3)and arm in ARMS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SALT+i)
        return Finish(arm)


def cuts(outputs):
    at=np.flatnonzero(outputs>=.5)
    return int(at[0])+1 if len(at)else -1


@torch.no_grad()
def choose(kit,table,question,ids):
    # The scorer vectorises steps on an immutable source trajectory.
    # Only the prefix up to and including the first stop is used.
    if len(ids)<=1:return dict.fromkeys(MODES,-1)
    y=rows(table,ids)
    intent=meaning([question]).expand(len(y),-1)
    motor=torch.from_numpy(y)
    out=dict(old=-1,fixed=cuts(fixed(y)))
    for a in ARMS:
        stop=kit[a](intent,motor)
        assert torch.isfinite(stop).all()
        out[a]=cuts(stop.sigmoid().numpy())
    return out

"""R3PONDERR. One revision, separating the price loss, evidence and the two futures."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ponder_cell import Contact,Unit,Decision,WIDTH,CHANNELS,DIMS,TICKS,EVENTS

CODE="R3PONDERR"
ARMS=tuple("ABCDEFGHIJ")
SALTS=(451873,907363)
ELECTRIC=dict(C=158,G=55)
STEPS=(1,2,4,8)


def proposal(arm):
    # A-H are a full factorial comparison. I and J re-use H.
    i=min(ARMS.index(arm),7)
    return dict(rank=bool(i&1),paired=bool(i&2),electric=bool(i&4))


def future(x):
    # Measured terminal currents, one per visual key, over four quiet
    # horizons ending at the fixed observation boundary. Never cross the
    # next utterance. Scale into a latent unit vector for each candidate.
    # The first 64 values are camera identity. Slots 64-67 measure mass.
    assert x.shape[-3:]==(TICKS,4,CHANNELS)
    start=torch.arange(TICKS,device=x.device)
    z=torch.cat([x[...,(start+d).clamp_max(TICKS-1),:,64:68] for d in STEPS],-1)
    return F.normalize(z-.25,dim=-1,eps=1.e-5)


class Decisive(Contact):
    def __init__(self,family,arm):
        nn.Module.__init__(self)
        self.arm=arm
        self.rules=proposal(arm)
        reduced=self.rules["electric"]
        n,h=(CHANNELS-64,ELECTRIC[family]) if reduced else (CHANNELS,WIDTH[family])
        self.cell=Unit(family,n,h)
        self.evidence=nn.Linear(h,1)
        self.value=nn.Linear(h*2,4)
        self.seen=nn.Linear(h,DIMS)

    def forward(self,x):
        return super().forward(x[...,64:] if self.rules["electric"] else x)

    def loss(self,x,utility,one,two,latent):
        a,p,y=self(x)
        if self.rules["rank"]:
            q=F.cross_entropy(a,utility.argmax(-1))
        else:
            q=(a-utility).square().mean()
        if self.rules["paired"]:
            forecast=-p.log_softmax(-1).gather(1,two).mean()
        else:
            forecast=F.cross_entropy(p,one)
        goal=latent.roll(1,0) if self.arm=="J" else latent
        aux=1.-(y*goal).sum(-1).mean()
        loss=q+.25*forecast+(.25 if self.arm in "IJ" else 0.)*aux
        return loss,torch.stack((q,forecast,aux)).detach()

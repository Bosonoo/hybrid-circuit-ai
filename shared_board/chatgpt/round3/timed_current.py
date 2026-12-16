"""R3FR. Native threshold and link-current offsets selected by event phase."""
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from feedback_current import DIMS, DIM, Drive, Pulse, Scoped
from timed_words import ABC, HOME, OUT, CODE, restore, checksum

SPEECH, IDLE = 128, 256
COURSES = 5


def accent(ids):
    """Start of a title-case run after the first letter of the raw line.

    A spelling convention, not a dictionary. It will fire for Paris as
    well as Rex and fail on a lowercase name. Include the input prefix.
    """
    upper=(ids>=ABC["A"]) & (ids<=ABC["Z"])
    lower=(ids>=ABC["a"]) & (ids<=ABC["z"])
    positions=torch.arange(ids.size(1),device=ids.device)
    beginning=upper & F.pad(lower[:,1:],(0,1),value=False) & (positions>0)
    return torch.where(beginning,positions+3,SPEECH).amin(1)


def route(terminal, change, ticks, spoken):
    marked=change<SPEECH
    reading=torch.where(spoken,4,2+(ticks>=change).long())
    phase=torch.where(marked,reading,spoken.long())
    return terminal*COURSES+phase


class Currents(nn.Module):
    """One set of threshold offsets per terminal and event phase."""
    def __init__(self):
        super().__init__()
        self.raw=nn.Parameter(torch.zeros(7*COURSES,DIM))
        self.register_buffer("limit",torch.cat([torch.full((n,),a)
            for n,a in zip(DIMS,(5.,4.,4.,1.25))]))

    def forward(self):
        return self.limit*self.raw.tanh()


class Timed(Drive,Scoped):
    def __init__(self,src,dev,router,modulation):
        super().__init__(src,dev,router)
        self.table=modulation().detach()

    def initial(self,batch):
        older=super().initial(batch)
        return (*older,torch.full_like(older[9],IDLE),torch.full_like(older[9],SPEECH))

    def message(self,state,indices,ids):
        state[12].index_fill_(0,indices,0)
        state[13].index_copy_(0,indices,accent(ids))
        return super().message(state,indices,ids)

    def step(self,x,state,extras=None):
        ticks,change=state[12:]
        voice=ticks.ge(SPEECH) | x.eq(0)
        which=route(state[9],change,ticks,voice)
        value=self.table.index_select(0,which)
        drive=torch.where(ticks.eq(IDLE)[:,None],0.,value)
        logits,nxt,trace=super().step(Pulse(x,drive),state[:12])
        end=ticks.eq(IDLE) | (x.eq(0)&ticks.eq(SPEECH))
        clock=torch.where(end,IDLE,torch.where(voice,SPEECH,ticks+1))
        return logits,(*nxt,clock,change),trace


def trained(tag,dev):
    net=Currents()
    net.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True))
    info=json.loads((OUT/CODE/(tag+"_fit.json")).read_text())
    assert checksum(net)==info["final"]
    return net.to(dev).eval().requires_grad_(False)

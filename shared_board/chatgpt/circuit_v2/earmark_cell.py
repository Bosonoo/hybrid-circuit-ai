"""A learned electrical return from a completed answer to the next visual question."""
import copy

import torch
from torch import nn
from notepad_cell import STEPS,CHANNELS,FIELD,Memory
from surpriser_cell import PATHS,Reply

WIDTH=48
SPAN=3.
SCALE=8.


def coded(logp):
    return torch.tanh((logp-logp.mean(-1,keepdim=True))/SCALE)


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.join=nn.Linear(FIELD+PATHS,WIDTH)
        self.shift=nn.Linear(WIDTH,STEPS*CHANNELS)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self,recent,signal):
        z=self.join(torch.cat((recent,coded(signal)),-1)).tanh()
        return SPAN*self.shift(z).tanh().reshape(-1,STEPS,CHANNELS)


def transmission(old,new,change,field,feedback):
    if not old:
        return new
    last=old[-1]
    m=Memory(*last[:-1])
    now=Memory(*new[-1][:-1])
    prior,_=change.at(m.recent)
    voltage=last[-1] if feedback else prior
    shift=field(now.recent,voltage)
    # Zero detects no previous answer tick, including a wait. No labels
    # or parsed text are passed in, and action currents cannot be changed.
    use=m.index.ne(0)[:,None,None]
    adjusted=now._replace(read=now.read+use*shift)
    return new[:-1]+(tuple(adjusted)+new[-1][-1:],)


class Earmark(Reply):
    def __init__(self,base,field,linked):
        assert base.hold
        super().__init__(base.body,base.region,base.port,base.change,True)
        self.field=field
        self.linked=linked

    def scan(self,raw,history,view):
        levels,new=super().scan(raw,history,view)
        return levels,transmission(history,new,self.change,self.field,self.linked)


def attach(w,net,feedback):
    from afterimage_cell import Retina
    desk=copy.copy(w.desk)
    desk.net=Earmark(w.net,net,feedback).eval().requires_grad_(False)
    return Retina(desk,True)

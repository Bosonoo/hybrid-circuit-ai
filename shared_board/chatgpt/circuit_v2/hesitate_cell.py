"""HESITATE. Simultaneous, differentiable access to provisional spelling certainty."""
import copy
import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from wholeword_cell import GAIN,STEPS
from notepad_cell import FIELD,split
from relevance_cell import CHARGES,Return

METER=9
WIDTH=FIELD+2*CHARGES+6
HIDDEN=24


class Signal(NamedTuple):
    menu:torch.Tensor
    context:torch.Tensor
    statistics:torch.Tensor


def currents(read,alphabet,mask):
    """No completed output, candidates, teacher-forced steps or converted text.

    The first stop may itself be uncertain. Every position contributes
    according to the probability that a previous position did not stop.
    """
    assert read.ndim==3 and read.shape[1:]==(12,16) and mask[3]
    z=GAIN*F.linear(read,alphabet)
    eligible=z.masked_fill(~mask,-torch.inf)
    prob=eligible.softmax(-1)
    values=prob.topk(2,dim=-1).values
    top=values[...,0]
    margin=top-values[...,1]
    stop=prob[...,3]
    carry=torch.cat((torch.ones_like(stop[:,:1]),(1.-stop).cumprod(1)[:,:-1]),1)
    count=carry.sum(1)
    w=carry/count[:,None]
    def pool(a):
        return (w*a).sum(1)
    entropy=-torch.special.xlogy(prob,prob).sum(-1)
    quote=pool(top)
    return torch.stack((quote,pool(entropy)/math.log(prob.shape[-1]),
          pool(margin),pool(prob.square().sum(-1)),pool((top-quote[:,None]).square()),
          ((1.-top)*carry).amax(1),count/STEPS,(stop*carry).sum(1),
          pool(read.square().mean(-1))),1)


def sense(net,raw,h,view):
    menu,tail=Return.scan(net,raw,h,view)
    old=h[-1][0] if h else menu.new_zeros(1,CHARGES)
    m=split(tail[:-1])[1]
    cues=menu.new_tensor([[float(view),float(not len(raw))]])
    context=torch.cat((m.recent,old,tail[-1][0],menu[None],cues),1)
    stat=currents(m.read,net.region.alphabet,net.port.mask)
    return Signal(menu[None],context,stat),tail


class Compass(nn.Module):
    """A competition on two existing wires. Write and wait cannot be raised here."""
    def __init__(self):
        super().__init__()
        self.scope=nn.Sequential(nn.Linear(WIDTH,HIDDEN),nn.Tanh(),nn.Linear(HIDDEN,1))
        self.ready=nn.Sequential(nn.Linear(METER,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.scope[-1].weight)
        nn.init.zeros_(self.scope[-1].bias)

    def forward(self,signal):
        menu,features,stat=signal
        scope=self.scope(features)[:,0]
        ready=self.ready(stat*3.)[:,0]
        use=(scope.sigmoid()*2.-1.).clamp_min(0.)
        mass=menu[:,1]+menu[:,3]
        revised=torch.stack((menu[:,0],torch.lerp(menu[:,1],mass*ready.sigmoid(),use),
                             menu[:,2],torch.lerp(menu[:,3],mass*(-ready).sigmoid(),use)),1)
        return revised,scope,ready


class Calibrated(Return):
    def __init__(self,prior,compass):
        # No extra memory, word lookup or hidden transition. The old context
        # remains on the same trajectory until a different action is taken.
        nn.Module.__init__(self)
        for k in ("body","region","port","context"):
            setattr(self,k,getattr(prior,k))
        self.compass=compass

    def scan(self,raw,h,view):
        info,z=sense(self,raw,h,view)
        return self.compass(info)[0][0],z


def attach(actor,model):
    from relevance_fit import Retina
    desk=copy.copy(actor.desk)
    desk.net=Calibrated(actor.net,model).eval().requires_grad_(False)
    return Retina(desk,True)

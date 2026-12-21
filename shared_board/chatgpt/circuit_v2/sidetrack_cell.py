"""SIDETRACK. Internal trace of the last eight output-path strengths. No access to scene roles."""
import torch
from torch import nn
import copy
from notepad_cell import Memory
from parchment_cell import sense
from afterimage_cell import Retina


def adjust(core,old,current,trace,is_page,neutral=False):
    # A change to only the outgoing read. Output ticks in the same turn
    # already updated the trace. Ordinary immediate handoff stays untouched.
    if not old or is_page:
        return current
    prior=Memory(*old[-1][:-1])
    use=prior.index.eq(0)[:,None,None]*trace[1][:,:,None]
    if not use.any():
        return current
    now=Memory(*current[-1][:-1])
    message=torch.zeros_like(trace[0]) if neutral else trace[0]
    drive=core.field(now.recent,message)
    now=now._replace(read=now.read+use*drive)
    return current[:-1]+(tuple(now)+current[-1][-1:],)


class Persist(nn.Module):
    def __init__(self,core,judge,neutral=False):
        super().__init__()
        self.core=core
        self.decision=judge
        self.neutral=neutral

    def scan(self,raw,history,view):
        context=history[:-1] if history else history
        levels,after=self.core.scan(raw,context,view)
        v=after[-1][-1]
        trace=history[-1] if history else (torch.zeros_like(v),torch.zeros_like(v[:,:1]))
        after=adjust(self.core,context,after,trace,view,self.neutral)
        if self.decision is not None and not view and context:
            levels=self.decision(sense(self.core,levels,after))[0][0]
        return levels,after+(trace,)

    def forward(self,ids,history):
        pred,after=self.core(ids,history[:-1])
        v=after[-1][-1]
        return pred,after+((v,torch.ones_like(v[:,:1])),)


def attach(w,judge=None,neutral=False):
    desk=copy.copy(w.desk)
    desk.net=Persist(w.net,judge,neutral).eval().requires_grad_(False)
    return Retina(desk,True)

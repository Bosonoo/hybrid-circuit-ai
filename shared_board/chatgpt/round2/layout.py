"""O1. A learned change to the picture page and its projections.
This layer holds no state. Every persistent tensor is in the parent.
"""
from typing import NamedTuple

import torch
from torch import nn

from pulse import Charge,Recurrent,D
from project import K
from lessons import W

SPAN = 116
WIDTH = 2*SPAN


class Signals(NamedTuple):
    local: torch.Tensor
    gate: torch.Tensor
    update: torch.Tensor
    what: torch.Tensor
    read: torch.Tensor
    hold: torch.Tensor
    offset: torch.Tensor
    timing: torch.Tensor
    speech: torch.Tensor


class Physical(NamedTuple):
    xy: torch.Tensor
    marks: torch.Tensor
    choice: torch.Tensor
    draw: torch.Tensor
    page: torch.Tensor
    context: torch.Tensor


def dims(arm,h):
    # Three terms in a charge link and the two GRU biases are counted.
    def size(code,n,a,b):
        unit = (lambda w,m:(3*w+4)*m) if code=="C" else (lambda w,m:3*(w+m+2)*m)
        return (unit(W*12+D+n,a)+7*(a+1)+unit(5*a+8,b)+(n*(a+1))
                +(3+K*3+2+4+4*SPAN+n)*(b+1)+(2*SPAN)*(n+1))
    if arm=="C":
        return 112,148
    target = size("C",112,112,148)
    pairs = [(i,j) for i in range(76,115,2) for j in range(98,145,2)]
    return min(pairs,key=lambda t:(round(abs(size("G",h,*t)/target-1),3),
                                    sum(((k-w)/w)**2 for k,w in zip(t,(92,122)))))


class Layout(nn.Module):
    """Two repeated segments of the existing clock. Each addresses the
    same local connections and existing plastic page. Destination and
    motion relative to it are both learned from the whole trajectory.
    """
    def __init__(self,arm,h):
        super().__init__()
        a,b = dims(arm,h)
        unit = Charge if arm=="C" else Recurrent
        self.local = unit(W*12+D+h,a,fast=True)
        self.attention = nn.Linear(a,7)
        self.relation = unit(5*a+8,b,fast=True)
        self.values = nn.Linear(a,h)
        self.sizes = (2,1,K,K*2,2,4,4*SPAN,h)
        self.drive = nn.Linear(b,sum(self.sizes))
        self.curve = nn.Linear(h,2*SPAN)
        with torch.no_grad():
            self.drive.bias[:3].copy_(torch.tensor([-.75,-.2,0.]))
            self.drive.weight[3:3+3*K] *= .34
            self.curve.weight *= .13
            self.curve.bias.zero_()

    def physical(self):
        return self.local.physical(),self.relation.physical()

    def sense(self,raw,letters,pos,fixed=None):
        ids,wires,signal = raw[:3]
        n,t = ids.shape
        if fixed is None:
            fixed = self.physical()
        src = torch.cat((letters,wires,signal),2).flatten(0,1)
        v = self.local(src[:,None].expand(-1,2,-1).contiguous(),params=fixed[0])[0][:,-1]
        features = v.reshape(n,t,-1)
        valid = ids>0
        rank = torch.arange(t,dtype=v.dtype,device=v.device)
        order = v.new_tensor([-.68,.68,0.,0.,0.,0.,0.])[:,None]*rank
        logits = 2.*self.attention(features).transpose(1,2)+order
        weight = logits.masked_fill(~valid[:,None],-1e4).softmax(-1)
        pooled = weight @ features
        values = self.values(pooled[:,:3]).tanh()
        mean = (features*valid[:,:,None]).sum(1)/valid.sum(-1,keepdim=True).clamp_min(1)
        context = torch.cat((mean,pooled[:,3:].flatten(1),weight[:,2] @ pos.tanh()),1)
        u = self.relation(context[:,None].expand(-1,2,-1).contiguous(),params=fixed[1])[0][:,-1]
        controls,g,w,r,hold,d,flags,speech = self.drive(u).split(self.sizes,1)
        where = (4.*w).softmax(1)*torch.sigmoid(3.*g)
        return Signals(values[:,:2],controls,where,values[:,2],
                       (4.*r.view(n,2,K)).softmax(2),torch.sigmoid(3.*hold[:,:,None]),
                       d.view(n,2,1,2),flags.view(n,2,SPAN,2),speech)

    def combine(self,s,old,page,ink,hard):
        # A single scalar current can protect the old page from an
        # ordinary edit. Reading happens before writing on this path.
        choice,draw = s.gate.split(1,1)
        take = (choice>0).float() if hard else (2.*choice).sigmoid()
        observe = torch.lerp(s.local,s.read @ page,s.hold)
        xy = self.curve(observe).view(len(choice),2,SPAN,2)+s.offset
        keep = torch.lerp(old,page,take[:,:,None])
        updated = torch.lerp(keep,s.what[:,None],(take*s.update)[:,:,None])
        context = ink.say(s.speech.tanh()).tanh()
        return Physical(xy,s.timing,choice,draw,updated,context)

    def inject(self,source,action,ink):
        # One forward pass. Transform the earlier drive and program.
        state = source.state
        choose = action.choice>0
        take = action.draw>0
        on = torch.where(choose,take.float(),state.link)
        xy = action.xy.flatten(1,2)
        moves,press = action.marks.flatten(1,2).split(1,2)
        bright = 2.*(moves>0).float()-1.
        pen = torch.where(take[:,None],press,-1.)
        trail = torch.cat((xy,bright,ink.request.expand_as(pen),pen),-1)
        tail = state.program.shape[1]-WIDTH
        at_rest = torch.cat((xy[:,-1:],-torch.ones_like(pen[:,-1:]),ink.request.expand_as(pen[:,-1:]),
                             -torch.ones_like(pen[:,-1:])),2)
        command = torch.cat((trail,at_rest.expand(-1,tail,-1)),1)
        program = torch.where(choose[:,:,None],command,state.program)
        _state = state._replace(page=action.page,program=program,link=on)
        return source._replace(state=_state,context=torch.where(choose,action.context,source.context))

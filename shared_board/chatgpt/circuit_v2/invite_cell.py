"""INVITE. An answer-availability current upstream of a fixed answer vs file split."""
import copy
from typing import NamedTuple
import torch
from torch import nn
from hesitate_cell import Calibrated,sense,CHARGES
from notepad_cell import FIELD

SITES=16
LENGTH=68
TAGS=2+2*CHARGES
V=4096


class Lights(NamedTuple):
    menu:torch.Tensor
    tags:torch.Tensor
    pieces:torch.Tensor


def capture(net,raw,h,page):
    signal,later=sense(net,raw,h,page)
    menu,_,_=net.compass(signal)
    # Current and preceding source voltages plus display and empty flags.
    x=signal.context
    tags=torch.cat((x[:,FIELD:FIELD+2*CHARGES],x[:,-2:]),1)
    ids=list(net.port.encode(raw)) if len(raw) else []
    assert len(ids)<=LENGTH and all(0<u<V for u in ids)
    values=torch.zeros(1,LENGTH,dtype=torch.long)
    values[0,:len(ids)]=torch.tensor(ids,dtype=torch.long)
    return Lights(menu,tags,values),later


def through(hold,writes):
    # Exact linear solution of the per-piece recurrence over this line.
    tail=torch.flip(torch.cumprod(torch.flip(hold,[1]),1),[1])
    carry=torch.cat((tail[:,1:],torch.ones_like(tail[:,:1])),1)
    return (carry*writes).sum(1)


def adjust(old,scope,want):
    # Shift a fraction of the non-Write mass without reallocating the
    # previous conditional preference for answering or consulting.
    assert old.shape[1]==4
    w,c,q,f=old.unbind(-1)
    total=c+f
    alpha=(2*scope.sigmoid()-1.).clamp_min(0.)
    # If there is no numerically meaningful direction, keep the old menu.
    alpha=alpha*(total>=1.e-30).float()
    share=want.sigmoid()
    delta=alpha*(q*share-total*(1-share))
    denom=total.clamp_min(1.e-30)
    return torch.stack((w,c+delta*(c/denom),q-delta,f+delta*(f/denom)),1).clamp_min(0.)


class Invitation(nn.Module):
    def __init__(self):
        super().__init__()
        self.events=nn.Embedding(V,2*SITES,padding_idx=0)
        self.join=nn.Linear(2*SITES+TAGS,32)
        self.decision=nn.Linear(32,2)
        with torch.no_grad():
            self.decision.weight[0].zero_()
            self.decision.bias[0].zero_()

    def forward(self,lights):
        old,extra,tokens=lights
        mask=tokens.ne(0)[...,None]
        cell,logit=self.events(tokens).chunk(2,-1)
        rate=torch.sigmoid(logit-1.5)*mask
        voltage=cell.tanh()
        last=through(1.-rate,rate*voltage)
        level=(voltage*mask).sum(1)/mask.sum(1).clamp_min(1).float().sqrt()
        x=torch.cat((last,level,extra),1)
        scope,live=self.decision(self.join(x).tanh()).unbind(-1)
        return adjust(old,scope,live),scope,live


class Readiness(Calibrated):
    def __init__(self,parent,field):
        super().__init__(parent,parent.compass)
        self.invitation=field

    def scan(self,raw,h,view):
        lights,next_state=capture(self,raw,h,view)
        return self.invitation(lights)[0][0],next_state


def attach(parent,field):
    from relevance_fit import Retina
    desk=copy.copy(parent.desk)
    desk.net=Readiness(parent.net,field).eval().requires_grad_(False)
    return Retina(desk,True)

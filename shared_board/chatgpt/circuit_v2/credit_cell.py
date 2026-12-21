"""Training-only sensitivity of the early writer's memory to its own linear deposit.

The deployed model is exactly scriptorium_cell.Writer. Nothing in this file
can read the course, the answers, the episode's name or the scoring labels.
"""
import math
import torch
from torch import nn
import book_cell
from book_duet import role
from scriptorium_cell import Pen,Writer,TAU,WIDTH

SIZE=2*WIDTH*(WIDTH+1)


def zero(pen,n):
    return pen.update.weight.new_zeros(n,2*WIDTH,WIDTH+1)


@torch.no_grad()
def advance(bank,previous,mixed,proposal,gate,rate,hold,series):
    """Advance one training block using values from its actual forward pass.

    Shapes are [streams, T, W] for mixed and the gate activities.
    For each row i, d u_i / d W_ij has no cross-row contributions when
    conditioning on the observed contacts. Bias is the final column.
    Products exclude the hold on the current deposit. At a reset the hold
    and rate both vanish. Avoid divisions by a product that might be zero.
    """
    b,t,w=hold.shape
    assert bank.shape==(b,2*w,w+1) and bank.dtype==mixed.dtype==torch.float32
    assert previous.shape==(b,w) and t>0
    prior=torch.cat((previous[:,None],series[:,:-1]),1)
    cumulative=hold.flip(1).cumprod(1).flip(1)
    future=torch.cat((cumulative[:,1:],torch.ones_like(hold[:,:1])),1)
    push=future*rate
    toward=push*(1.-proposal.square())
    speed=push*(1.-gate)*(proposal-prior)
    factors=torch.cat((toward,speed),-1)
    inputs=torch.cat((mixed,torch.ones_like(mixed[:,:,:1])),2)
    direct=torch.bmm(factors.transpose(1,2),inputs)
    fade=cumulative[:,0].repeat(1,2).unsqueeze(-1)
    return fade*bank+direct


@torch.no_grad()
def partial(bank,incoming):
    assert bank.shape==(len(incoming),2*incoming.shape[-1],incoming.shape[-1]+1)
    assert bank.dtype==incoming.dtype==torch.float32
    return (bank*incoming.repeat(1,2).unsqueeze(-1)).sum(0)


@torch.no_grad()
def contribute(linear,bank,previous):
    assert previous.grad is not None
    added=partial(bank,previous.grad)
    ordinary=torch.cat((linear.weight.grad,linear.bias.grad[:,None]),1)
    linear.weight.grad.add_(added[:,:-1])
    linear.bias.grad.add_(added[:,-1])
    return torch.stack((added.norm(),ordinary.norm(),(ordinary*added).sum(),
                        bank.norm(),previous.grad.norm()))


class Learn(Pen):
    """Capture a single block. Inference never needs this class."""
    taps=None
    def forward(self,contacts,tokens,state):
        assert self.early==1. and self.taps is None
        previous,delay,speaker,level=state
        side=role(tokens,speaker)
        reset=tokens.eq(0).unsqueeze(-1)
        write=(side.lt(0)&tokens.ge(8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        before=torch.cat((delay[:,None],front[:,:-1]),1).masked_fill(reset,0.)
        gain=torch.where(write,math.exp(-1./TAU),1.).float().masked_fill(reset,0.)
        power=book_cell.scan(gain,reset.float(),level,self.fast)
        availability=torch.cat((level[:,None],power[:,:-1]),1)
        mixed=front+self.lag.sigmoid()*(before-front)
        target,raw=self.update(mixed).float().chunk(2,-1)
        eligibility=(1.-self.early)+self.early*availability
        gate=raw.sigmoid()
        rate=gate*write*eligibility
        hold=(1.-rate).masked_fill(reset,0.)
        proposal=target.tanh()
        value=book_cell.scan(hold,rate*proposal,previous,self.fast)
        signal=(1.+self.attend(front).float().tanh())*value
        tail=(value[:,-1].contiguous(),front[:,-1].contiguous(),side[:,-1:].contiguous(),
              power[:,-1].contiguous())
        if torch.is_grad_enabled():
            # Use the effective input to Linear under the course's BF16 autocast.
            m=mixed.detach()
            if torch.is_autocast_enabled(contacts.device.type):
                m=m.to(torch.get_autocast_dtype(contacts.device.type)).float()
            self.taps=tuple(x.detach() for x in (previous,m,proposal,gate,rate,hold,value))
        return self.send(signal).float(),tail

    def finish(self,eligibility,previous):
        assert self.taps is not None and previous.is_leaf
        incoming=contribute(self.update,eligibility,previous)
        result=advance(eligibility,*self.taps)
        self.taps=None
        return result,incoming


class Practice(Writer):
    def __init__(self,parent,study,fast=False):
        nn.Module.__init__(self)
        assert study=="early"
        self.base=parent.base
        self.goal=parent.goal
        self.d=parent.d
        self.trace=Learn(self.d,study,fast)
        self.study=study
        assert book_cell.count(self.trace)==256*self.d+49664

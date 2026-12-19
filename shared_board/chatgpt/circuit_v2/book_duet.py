"""Selective deposition of the owner's message and the circuit's own reply.

One three-level latch reuses the owner indicator. No reference answer and
no transcript. Width, state size and trainable values match the RIVET control.
"""
import math

import torch
from book_cell import Rail,norm
from book_rivet import Rivet
from book_scan import scan


def role(tokens,old):
    k=torch.arange(1,tokens.size(1)+1,device=tokens.device)
    edges=(k*(tokens<4)).cummax(1).values
    line=(tokens==1).float()-(tokens==2).float()
    return torch.cat((old,line),1).gather(1,edges)


class Duet(Rivet):
    def __init__(self,size="small",fast=True,separate=True):
        super().__init__(size,fast,retain=True)
        self.separate=separate
        rails=1.-2.*(torch.arange(self.rows)%2).float()
        self.register_buffer("rails",rails,persistent=False)

    def deposit(self,drive,old,stim,tokens,bank):
        previous,speaker=bank
        side=role(tokens,speaker)
        present=((side!=0.)&(tokens>=8))[:,:,None]
        eligible=side[:,:,None]==self.rails if self.separate else torch.ones_like(present)
        trigger=torch.tanh(self.contacts(drive).float())
        prior=torch.cat((old[:,None],drive[:,:-1]),1)
        event=torch.tanh(self.contacts(prior).float())
        alpha=torch.sigmoid(self.rate(drive).float()+self.slow)*(present&eligible)
        loss=alpha*event.abs()
        hold=(1.-loss).masked_fill((tokens==0)[:,:,None],0.)
        hold=hold.unsqueeze(-1).expand(-1,-1,-1,self.width).flatten(2)
        aligned=self.embedding(self.related[tokens])[...,:self.width]*math.sqrt(self.d)
        value=torch.tanh(.66*norm(stim[...,:self.width]+aligned))
        incoming=((alpha*event).unsqueeze(-1)*value.unsqueeze(-2)).flatten(2)
        memory=scan(hold,incoming,previous,self.fast)
        return memory,trigger,(memory[:,-1].contiguous(),side[:,-1:].contiguous())


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Duet or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if extra or set(missing)!={"contacts.weight","address.weight","rate.weight","slow","couple.weight"}:
        raise ValueError("unexpected transfer")
    if net.couple.weight.count_nonzero().item():
        raise ValueError("non-neutral port")

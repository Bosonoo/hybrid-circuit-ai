"""Interleave typed answers, another speaker and optically observed pages.

Contact 7 delimits a screen observation within a reply. The latch indicates
the current role, never the requested role or the task. No page content,
prior answer or action list is held outside the recurrent state.
"""
import math

import torch
from torch import nn
from book_cell import Rail,norm
from book_duet import Duet,role
from book_pad import feedback
from book_scan import scan


def sources(tokens,old):
    # Levels 0 quiet, 1 listener, -1 speaking, -2 page within speaking.
    # Prefix parity relative to the last control boundary. A chunk can
    # begin within a document and need not contain either delimiter.
    incoming=torch.where(old==-2,-1.,old)
    signal=role(tokens,incoming)
    k=torch.arange(1,tokens.size(1)+1,device=tokens.device)
    boundary=(k*(tokens<4)).cummax(1).values
    toggles=(tokens==7).long().cumsum(1)+(old==-2).long()
    start=torch.cat((torch.zeros_like(old,dtype=torch.long),toggles),1)
    odd=(toggles-start.gather(1,boundary))%2==1
    return torch.where((signal==-1)&odd,-2.,signal)


class Scrap(Duet):
    def __init__(self,size="small",fast=True,divide=True):
        super().__init__(size,fast,separate=True)
        self.divide=divide
        self.lamps=nn.Linear(3,self.d,bias=False)
        nn.init.zeros_(self.lamps.weight)
        # Interleave the three groups across the same spread of decay times.
        group=torch.tensor([1.,-1.,1.,-2.]).repeat(self.rows//4)
        self.register_buffer("group",group,persistent=False)

    def project(self,values):
        return self.lamps(values)*5.

    def practice(self,row,previous):
        return self((row&4095).long(),previous,current=self.project(feedback((row>>12)&7)))

    def deposit(self,drive,old,stim,tokens,bank):
        previous,speaker=bank
        side=sources(tokens,speaker)
        present=((side!=0.)&(tokens>=8))[:,:,None]
        if self.divide:
            eligible=side[:,:,None]==self.group
        else:
            eligible=(side[:,:,None]>0.)==(self.group>0.)
        trigger=torch.tanh(self.contacts(drive).float())
        prior=torch.cat((old[:,None],drive[:,:-1]),1)
        event=torch.tanh(self.contacts(prior).float())
        alpha=torch.sigmoid(self.rate(drive).float()+self.slow)*(present&eligible)
        hold=(1.-alpha*event.abs()).masked_fill((tokens==0)[:,:,None],0.)
        hold=hold.unsqueeze(-1).expand(-1,-1,-1,self.width).flatten(2)
        aligned=self.embedding(self.related[tokens])[...,:self.width]*math.sqrt(self.d)
        value=torch.tanh(.66*norm(stim[...,:self.width]+aligned))
        incoming=((alpha*event).unsqueeze(-1)*value.unsqueeze(-2)).flatten(2)
        memory=scan(hold,incoming,previous,self.fast)
        return memory,trigger,(memory[:,-1].contiguous(),side[:,-1:].contiguous())


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Scrap or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if extra or set(missing)!={"contacts.weight","address.weight","rate.weight","slow","couple.weight","lamps.weight"}:
        raise ValueError("unexpected transfer")
    if net.couple.weight.count_nonzero().item() or net.lamps.weight.count_nonzero().item():
        raise ValueError("non-neutral port")

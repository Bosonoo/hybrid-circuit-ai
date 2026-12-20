"""One extra set of electrical contacts inside the running language transition.

A single parameter-free time constant differs between the two fits. Both
versions store and update exactly the same kinds of voltages. Inference has
no string history, saved request, position in a story or teacher input.
"""
import math
import torch
from torch import nn
import book_cell
from book_pledge import speakers

WIDTH=128
VIEWS=("fade","steady")
TAU=32.


class Goal(nn.Module):
    def __init__(self,d,mode,fast):
        super().__init__()
        assert mode in VIEWS
        self.mode=mode
        self.decay=1. if mode=="steady" else math.exp(-1./TAU)
        self.fast=fast
        self.contacts=nn.Linear(d,WIDTH,bias=False)
        self.lag=nn.Parameter(torch.linspace(-2.,2.,WIDTH))
        self.update=nn.Linear(WIDTH,2*WIDTH)
        self.attend=nn.Linear(WIDTH,WIDTH)
        self.send=nn.Linear(WIDTH,d,bias=False)
        with torch.no_grad():
            nn.init.normal_(self.contacts.weight,std=1./math.sqrt(d))
            nn.init.normal_(self.update.weight,std=1./math.sqrt(WIDTH))
            nn.init.zeros_(self.update.bias)
            self.update.bias[WIDTH:].copy_(torch.linspace(-4.,-.5,WIDTH))
            nn.init.normal_(self.attend.weight,std=.5/math.sqrt(WIDTH))
            nn.init.zeros_(self.attend.bias)
            nn.init.zeros_(self.send.weight)
        assert book_cell.count(self)==d*256+49664

    def initial(self,n):
        z=self.contacts.weight.new_zeros
        return z(n,WIDTH),z(n,WIDTH),z(n,1),z(n,1)

    def forward(self,contacts,tokens,state):
        memory,delay,owner,level=state
        active=speakers(tokens,owner)
        clear=tokens.eq(0).unsqueeze(-1)
        writes=((active>0.) & (tokens>=8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        old=torch.cat((delay[:,None],front[:,:-1]),1).masked_fill(clear,0.)
        mixed=front+self.lag.sigmoid()*(old-front)
        candidate,rate=self.update(mixed).float().chunk(2,-1)
        rate=rate.sigmoid()*writes
        retain=(1.-rate).masked_fill(clear,0.)
        incoming=candidate.tanh()*rate
        trace=book_cell.scan(retain,incoming,memory,self.fast)
        # 1 means "owner begins", 2 means "assistant begins", 3 ends a turn.
        # Unlabelled prose streams have no request and remain at zero.
        start=tokens.eq(1).unsqueeze(-1)
        producing=(tokens.ge(8)&active.eq(0.)).unsqueeze(-1)
        carry=torch.where(producing,self.decay,1.).float().masked_fill(start|clear,0.)
        available=book_cell.scan(carry,start.float(),level,self.fast)
        read=(1.+self.attend(front).float().tanh())*trace
        read=read*available*(active==0.).unsqueeze(-1)
        out=self.send(read).float()
        new=(trace[:,-1].contiguous(),front[:,-1].contiguous(),active[:,-1:].contiguous(),
             available[:,-1].contiguous())
        return out,new


class Longview(nn.Module):
    def __init__(self,base,mode,fast=False):
        super().__init__()
        self.base=base
        self.d=base.d
        self.goal=Goal(self.d,mode,fast)

    @property
    def embedding(self):
        return self.base.embedding

    def initial(self,n):
        return self.base.initial(n)+(self.goal.initial(n),)

    def forward(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        drive=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            drive=drive+current
        change,tail=self.goal(drive,tokens,previous[-1])
        inlet=change if current is None else current+change
        logits,state=self.base(tokens,previous[:-1],inlet)
        return logits,state+(tail,)

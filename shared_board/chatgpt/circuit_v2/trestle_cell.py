"""TRESTLE. Test a signed association against a bounded sum in the same circuit."""
import math
import torch
from torch import nn
import book_cell
from book_duet import role
from trestle_cases import COURSES,WIDTH


class Contacts(nn.Module):
    def __init__(self,d,study,fast):
        super().__init__()
        assert study in COURSES
        self.study=study
        self.fast=fast
        self.contacts=nn.Linear(d,WIDTH,bias=False)
        self.update=nn.Linear(WIDTH,4*WIDTH)
        self.attend=nn.Linear(WIDTH,WIDTH)
        self.send=nn.Linear(WIDTH,d,bias=False)
        with torch.no_grad():
            nn.init.normal_(self.contacts.weight,std=d**-.5)
            nn.init.normal_(self.update.weight,std=WIDTH**-.5)
            nn.init.normal_(self.attend.weight,std=WIDTH**-.5)
            nn.init.zeros_(self.update.bias)
            self.update.bias[WIDTH:2*WIDTH].copy_(torch.linspace(-2.5,0.,WIDTH))
            self.update.bias[3*WIDTH:].copy_(torch.linspace(-5.,-1.5,WIDTH))
            nn.init.zeros_(self.attend.bias)
            nn.init.zeros_(self.send.weight)

    def initial(self,n):
        empty=self.contacts.weight.new_zeros
        return empty(n,WIDTH),empty(n,WIDTH),empty(n,1)

    def forward(self,contacts,tokens,state):
        old,delay,speaker=state
        side=role(tokens,speaker)
        clear=tokens.eq(0).unsqueeze(-1)
        write=(side.gt(0)&tokens.ge(8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        target,speed,value,strength=self.update(front).float().chunk(4,-1)
        speed=speed.sigmoid()*write
        cue=book_cell.scan((1.-speed).masked_fill(clear,0.),speed*target.tanh(),delay,self.fast)
        prior=torch.cat((delay[:,None],cue[:,:-1]),1).masked_fill(clear,0.)
        value=value.tanh()
        if self.study=="product":
            signal=prior*value
        else:
            signal=.5*(prior+value)
        strength=strength.sigmoid()*write
        deposited=book_cell.scan((1.-strength).masked_fill(clear,0.),strength*signal,old,self.fast)
        read=deposited*(1.+(cue+self.attend(front).float()).tanh())
        tail=(deposited[:,-1].contiguous(),cue[:,-1].contiguous(),side[:,-1:].contiguous())
        return self.send(read).float(),tail


class Writer(nn.Module):
    def __init__(self,parent,study,fast=False):
        super().__init__()
        self.base=parent.base
        self.goal=parent.goal
        self.d=parent.d
        self.trace=Contacts(self.d,study,fast)
        self.study=study
        assert book_cell.count(self.trace)==256*self.d+82560

    @property
    def embedding(self):
        return self.base.embedding

    def initial(self,n):
        return self.base.initial(n)+(self.goal.initial(n),self.trace.initial(n))

    def forward(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        drive=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            drive=drive+current
        old,req=self.goal(drive,tokens,previous[-2])
        own,write=self.trace(drive,tokens,previous[-1])
        inlet=old if current is None else current+old
        logits,tail=self.base(tokens,previous[:-2],inlet+own)
        return logits,tail+(req,write)

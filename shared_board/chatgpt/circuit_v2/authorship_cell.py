"""AUTHORSHIP. Give the writer its own slow activity, or add the same capacity to the owner.

No answer/choice event, time index, file, examiner, future word or inference store.
The role contact already arrives in the inherited turn protocol. The current word
can contribute to the next prediction only after it has actually been consumed.
"""
import math

import torch
from torch import nn
import book_cell
from book_duet import role
from longview_cell import WIDTH,Goal

CONDITIONS=("owner","writer")


class Trace(Goal):
    def __init__(self,d,condition,fast):
        super().__init__(d,"steady",fast)
        assert condition in CONDITIONS
        self.polarity=1. if condition=="owner" else -1.

    def initial(self,n):
        return super().initial(n)[:3]

    def forward(self,contacts,tokens,state):
        previous,delay,speaker=state
        side=role(tokens,speaker)
        reset=tokens.eq(0).unsqueeze(-1)
        write=(side.eq(self.polarity)&tokens.ge(8)).unsqueeze(-1)
        front=self.contacts(book_cell.norm(contacts)).float()
        before=torch.cat((delay[:,None],front[:,:-1]),1).masked_fill(reset,0.)
        mixed=front+self.lag.sigmoid()*(before-front)
        target,rate=self.update(mixed).float().chunk(2,-1)
        rate=rate.sigmoid()*write
        hold=(1.-rate).masked_fill(reset,0.)
        value=book_cell.scan(hold,rate*target.tanh(),previous,self.fast)
        # Read even during the question. A later statement can change how
        # the earlier association is used without changing the trace itself.
        signal=(1.+self.attend(front).float().tanh())*value
        out=self.send(signal).float()
        return out,(value[:,-1].contiguous(),front[:,-1].contiguous(),side[:,-1:].contiguous())


class Authorship(nn.Module):
    def __init__(self,parent,condition,fast=False):
        super().__init__()
        self.base=parent.base
        self.goal=parent.goal
        self.d=parent.d
        self.base.requires_grad_(False)
        self.goal.requires_grad_(True)
        self.trace=Trace(self.d,condition,fast)
        self.condition=condition
        assert book_cell.count(self.trace)==256*self.d+49664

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

    def delta(self):
        return {k:v for k,v in self.state_dict().items() if not k.startswith("base.")}

    def load_delta(self,state):
        assert set(state)==set(self.delta())
        missing,unexpected=self.load_state_dict(state,strict=False)
        assert not unexpected and all(k.startswith("base.") for k in missing)
        return self


def exchange(a,b):
    """Examiner-only. Replace just 128 voltages after the writer has finished a reply."""
    x,lag,side=a[-1]
    assert x.shape==b[-1][0].shape and x.shape[-1]==WIDTH
    return a[:-1]+((b[-1][0].clone(),lag,side),)


def mute(a):
    x,lag,side=a[-1]
    return a[:-1]+((torch.zeros_like(x),lag,side),)

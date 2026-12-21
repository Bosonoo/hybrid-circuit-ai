"""One decaying write current for the writer. No transcript or position lookup."""
import math
import torch
from torch import nn
import book_cell
from authorship_cell import Trace
from book_duet import role
from scriptorium_cases import COURSES,TAU,WIDTH


class Pen(Trace):
    def __init__(self,d,study,fast):
        super().__init__(d,"writer",fast)
        assert study in COURSES
        self.early=float(study=="early")

    def initial(self,n):
        return super().initial(n)+(self.contacts.weight.new_ones(n,1),)

    def forward(self,contacts,tokens,state):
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
        target,rate=self.update(mixed).float().chunk(2,-1)
        # Maintain exactly the same activity in both arms. Change one coupling.
        eligibility=(1.-self.early)+self.early*availability
        rate=rate.sigmoid()*write*eligibility
        hold=(1.-rate).masked_fill(reset,0.)
        value=book_cell.scan(hold,rate*target.tanh(),previous,self.fast)
        signal=(1.+self.attend(front).float().tanh())*value
        tail=(value[:,-1].contiguous(),front[:,-1].contiguous(),side[:,-1:].contiguous(),
              power[:,-1].contiguous())
        return self.send(signal).float(),tail


class Writer(nn.Module):
    def __init__(self,parent,study,fast=False):
        super().__init__()
        self.base=parent.base
        self.goal=parent.goal
        self.d=parent.d
        self.trace=Pen(self.d,study,fast)
        self.study=study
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


def intervene(state,kind,other=None):
    value,*lag=state[-1]
    assert value.shape[-1]==WIDTH
    if kind=="erase":
        change=torch.zeros_like(value)
    elif kind=="swap":
        change=other[-1][0]
        assert change.shape==value.shape
    elif kind=="sham":
        change=value
    else:
        raise ValueError("unsupported")
    return state[:-1]+((change.clone(),*lag),)

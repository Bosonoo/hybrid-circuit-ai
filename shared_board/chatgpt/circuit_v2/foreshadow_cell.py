"""FORESHADOW. Two bounded currents added to a single electrical writer.

The account and proposed interpretation change inside the same transition.
No question classes, role names, episode labels or string operations are inputs.
"""
from pathlib import Path
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_scan import scan
from book_pledge import speakers
from seafold_wire import select

D=128
ARMS=("persist","forecast","renew")
HEADS=(12,12,12,7)


class Advance(nn.Module):
    def __init__(self,width,branch,fast=False):
        super().__init__()
        assert branch in ARMS
        self.renew=branch=="renew"
        self.fast=fast
        self.take=nn.Linear(width,2*D)
        self.observe=nn.Linear(width,2*D)
        self.use=nn.Linear(D,2*D,bias=False)
        self.returning=nn.Linear(D,width,bias=False)
        self.teacher=nn.Linear(D,sum(HEADS))
        nn.init.constant_(self.take.bias[D:],-2.5)
        nn.init.constant_(self.observe.bias[D:],-2.)
        nn.init.zeros_(self.returning.weight)

    def initial(self,n):
        return tuple(self.take.weight.new_zeros(n,D)for _ in range(2))

    def forward(self,h,tokens,voice,earlier):
        a,p=earlier
        user=speakers(tokens,voice)
        writes=user.gt(0)&tokens.ge(8)
        reset=tokens.eq(0).unsqueeze(-1)
        content,access=self.take(h).float().chunk(2,-1)
        rate=access.sigmoid()*writes.unsqueeze(-1)
        evidence=scan((1.-rate).masked_fill(reset,0.),rate*content.tanh(),a,self.fast)
        drive,gate=(self.observe(h).float()+self.use(evidence).float()).chunk(2,-1)
        change=gate.sigmoid()*(~reset)
        old=torch.cat((a[:,None],evidence[:,:-1]),dim=1)
        retain=(1.-change).masked_fill(reset,0.)
        # Same arithmetic in either case, change only which path has feedback.
        recent=retain*float(self.renew)
        proposal=scan(retain-recent,change*drive.tanh()+recent*old,p,self.fast)
        current=2.*torch.tanh(.5*self.returning(proposal).float())
        return current,proposal,(evidence[:,-1].contiguous(),proposal[:,-1].contiguous())


class Author(nn.Module):
    def __init__(self,parent,arm,fast):
        super().__init__()
        self.writer=parent
        self.intent=Advance(parent.d,arm,fast)
        self.arm=arm

    def initial(self,n):
        return self.writer.initial(n)+(self.intent.initial(n),)

    def enabled(self):
        return nn.ModuleDict(dict(inherited=select(self.writer),extra=self.intent))

    def stage(self,tokens,previous):
        # Follow the exact existing author to the last spelling projection.
        model=self.writer
        base=model.base
        src=previous[:-1]
        assert src[-4][1].shape==(len(tokens),1)
        x=model.embedding(tokens)*math.sqrt(model.d)
        goal,ask=model.goal(x,tokens,src[-2])
        own,ink=model.trace(x,tokens,src[-1])
        v,tail,light=base.circuit(tokens,src[:-2],goal+own)
        dx,proposal,ready=self.intent(v,tokens,src[-4][1],previous[-1])
        same,twin=torch.tanh(base.intensity(v).float()).chunk(2,-1)
        mixed=torch.cat((same*light,twin*light),-1)
        voltage=F.linear(v+dx,base.embedding.weight)
        delta=F.linear(mixed,base.both)*(18./base.echo_width)
        return voltage+delta,tail+(ask,ink,ready),proposal

    def forward(self,tokens,previous=None):
        if previous is None:previous=self.initial(len(tokens))
        logits,next_state,_=self.stage(tokens,previous)
        return logits,next_state

"""PLOTLINE. A held event and a current request in a single electrical writer.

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
from plotline_contact import READ

D=128
ARMS=("linked","pooled","shuffled")
CARRY=96
HEADS=(12,12,12,7)


class Advance(nn.Module):
    def __init__(self,width,branch,fast=False):
        super().__init__()
        assert branch in ARMS
        self.replace=False
        self.fast=fast
        self.take=nn.Linear(width,2*D)
        self.observe=nn.Linear(width,2*D)
        self.use=nn.Linear(D,2*D,bias=False)
        self.returning=nn.Linear(D,width,bias=False)
        self.teacher=nn.Linear(D,sum(HEADS))
        self.here=nn.Linear(width,D)
        self.there=nn.Linear(D,D,bias=False)
        self.binding=nn.Linear(READ,D,bias=False)
        nn.init.constant_(self.take.bias[D:],-2.5)
        nn.init.constant_(self.observe.bias[D:],-2.)
        nn.init.zeros_(self.returning.weight)

    def initial(self,n):
        return tuple(self.take.weight.new_zeros(n,D)for _ in range(2))

    def forward(self,h,tokens,voice,earlier,sensed):

        a,p=earlier
        user=speakers(tokens,voice)
        writes=user.gt(0)&tokens.ge(8)
        previous=torch.cat((voice,user[:,:-1]),dim=1)
        reset=tokens.eq(0).unsqueeze(-1)
        # The short trace only collects the incoming line. The other
        # voltages including the parent are NOT reset at the speaker mark.
        clear=reset|tokens.eq(1).unsqueeze(-1)
        content,access=self.take(h).float().chunk(2,-1)
        rate=access.sigmoid()*writes.unsqueeze(-1)
        evidence=scan((1.-rate).masked_fill(clear,0.),rate*content.tanh(),a,self.fast)
        drive,gate=(self.observe(h).float()+self.use(evidence).float()).chunk(2,-1)
        close=(previous.gt(0)&tokens.eq(3)).unsqueeze(-1)
        change=gate.sigmoid()*close
        # A new proposal can appear only on the owner's closing boundary.
        # Both learned paths use the same rate and same numerical work.
        allow=(~(reset|close)).float()
        prior=(1.-change[...,:CARRY]).masked_fill(reset,0.)
        prior=prior*float(not self.replace)+allow*float(self.replace)
        keep=torch.cat((prior,allow.expand(-1,-1,D-CARRY)),dim=2)
        proposal=scan(keep.contiguous(),(change*drive.tanh()).contiguous(),p,self.fast)
        # Response current depends on the presently spoken context too.
        x=self.here(h).float().tanh()
        # The original integrators run unchanged. Read the joint activity
        # at a common point before the loss-only probe and the next piece.
        used=proposal+self.binding(3.*sensed).float().tanh()
        y=self.there(used).float().tanh()
        current=2.*torch.tanh(.5*self.returning(x*y).float())
        return current,used,gate,(evidence[:,-1].contiguous(),proposal[:,-1].contiguous())


class Author(nn.Module):
    def __init__(self,parent,arm,fast,field):
        super().__init__()
        self.writer=parent
        self.intent=Advance(parent.d,arm,fast)
        self.arm=arm
        self.field=field

    def initial(self,n):
        return self.writer.initial(n)+(self.intent.initial(n),(self.field.initial(n),))

    def enabled(self):
        return nn.ModuleDict(dict(inherited=select(self.writer),extra=self.intent))

    def stage(self,tokens,previous,evidence=False,cached=None):
        # Follow the exact existing author to the last spelling projection.
        model=self.writer
        base=model.base
        src=previous[:-2]
        # Only a verified practice accelerator can supply cached contacts.
        # A deployed step always recomputes from individual incoming pieces.
        if cached is None:
            if tokens.shape[1]==1:
                trail=self.field(tokens,previous[-1][0])
                sensed=trail[:,None,-READ:]
            else:
                sensed,trail=self.field.fold(tokens,previous[-1][0])
        else:
            assert self.training
            sensed,trail=cached
        assert src[-4][1].shape==(len(tokens),1)
        x=model.embedding(tokens)*math.sqrt(model.d)
        goal,ask=model.goal(x,tokens,src[-2])
        own,ink=model.trace(x,tokens,src[-1])
        v,tail,light=base.circuit(tokens,src[:-2],goal+own)
        dx,proposal,gate,ready=self.intent(v,tokens,src[-4][1],previous[-2],sensed)
        same,twin=torch.tanh(base.intensity(v).float()).chunk(2,-1)
        mixed=torch.cat((same*light,twin*light),-1)
        voltage=F.linear(v+dx,base.embedding.weight)
        delta=F.linear(mixed,base.both)*(18./base.echo_width)
        # A read only tap. A label or side prediction cannot alter the forward path.
        if evidence:return voltage+delta,tail+(ask,ink,ready,(trail,)),proposal,v+dx
        return voltage+delta,tail+(ask,ink,ready,(trail,)),proposal,gate

    def forward(self,tokens,previous=None):
        if previous is None:previous=self.initial(len(tokens))
        logits,next_state,_,_=self.stage(tokens,previous)
        return logits,next_state

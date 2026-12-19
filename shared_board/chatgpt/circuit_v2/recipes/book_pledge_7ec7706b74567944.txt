"""Speaker-sensitive contact plasticity in a single electrical cascade.

One scalar per input contact, eight learned rows and a speaker latch.
No target, text retrieval, external sequence, decoding constraint or task ID.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,VOCAB,norm
from book_scan import scan


def speakers(symbols,prev):
    # Exact bistable latch. The same update in scalar and parallel time.
    # Corpus separators and turn ends are never writable text.
    codes=symbols<4
    index=torch.arange(1,symbols.size(1)+1,device=symbols.device)
    last=torch.cummax(codes.long()*index,dim=1).values
    marks=torch.cat((prev,(symbols==1).float()),1)
    return marks.gather(1,last)


class Pledge(Rail):
    rows=8
    width=256

    def __init__(self,size="small",fast=True,locked=True):
        super().__init__(size,fast)
        self.fast=fast
        self.locked=locked
        self.sensitivity=nn.Linear(self.d,self.rows+1,bias=False)
        self.rate=nn.Parameter(torch.linspace(-5.,-.8,self.rows))
        self.read=nn.Linear(self.d,self.rows,bias=False)
        self.ports=nn.Linear(self.width,self.d,bias=False)
        self.boost=nn.Linear(self.d,1,bias=False)
        for layer in (self.sensitivity,self.read):
            nn.init.normal_(layer.weight,std=.8/math.sqrt(self.d))
        nn.init.zeros_(self.ports.weight)
        nn.init.zeros_(self.boost.weight)

    def initial(self,n):
        m=self.embedding.weight
        return super().initial(n)+((m.new_zeros(n,VOCAB),m.new_zeros(n,self.rows*self.width),m.new_zeros(n,1)),)

    def charge(self,inp,voltage,tokens,old):
        # One conductance update on an activated electrode. Each voltage
        # stays bounded, including repeated presentations. The lexical bank
        # starts afresh for a user turn. Learned summaries can span turns.
        trace,notes,prior=old
        role=speakers(tokens,prior)
        write=(tokens>=8)&((role>0.)|(not self.locked))
        cut=(tokens==0)|(tokens==1)
        alpha=self.sensitivity(inp).float()
        on=(tokens[:,:,None]==torch.arange(VOCAB,device=tokens.device)).float()
        fire=torch.sigmoid(alpha[:,:,:1])*write[:,:,None]*on
        active=scan((1.-fire).masked_fill(cut[:,:,None],0.),fire,trace,self.fast)
        # No read access to data outside the current stream or later steps.
        gate=torch.sigmoid(alpha[:,:,1:]+self.rate)*write[:,:,None]
        carry=((1.-gate)*(tokens!=0)[:,:,None]).unsqueeze(-1)
        keep=carry.expand(-1,-1,-1,self.width).flatten(2)
        note=torch.tanh(.62*voltage[...,:self.width])
        stimulus=(gate[:,:,:,None]*note[:,:,None,:]).flatten(2)
        memory=scan(keep,stimulus,notes,self.fast)
        query=F.softplus(self.read(inp).float()).square()
        share=query/(.25+query.sum(-1,keepdim=True))
        n,t=tokens.shape
        recalled=(share[...,None]*memory.view(n,t,self.rows,self.width)).sum(2)
        return active,recalled,(active[:,-1].contiguous(),memory[:,-1].contiguous(),role[:,-1:].contiguous())

    def transition(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        reset=(tokens==0).unsqueeze(-1)
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-1],strict=True)):
            if i==2:
                a=norm(x)
                active,summary,bank=self.charge(a,a,tokens,previous[-1])
            if i==4:
                x=x+self.ports(norm(summary)).float()
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x),tuple(states)+(bank,),active

    def sense(self,tokens,previous=None,current=None):
        y,state,_=self.transition(tokens,previous,current)
        return y,state

    def forward(self,tokens,previous=None,current=None):
        x,state,trace=self.transition(tokens,previous,current)
        boost=10.*torch.tanh(self.boost(x).float())
        return F.linear(x,self.embedding.weight)+boost*trace,state


def transplant(net,prior):
    if type(prior) is not Rail or not isinstance(net,Pledge) or prior.d!=net.d:
        raise ValueError("parent mismatch")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if set(missing)!={"rate","sensitivity.weight","read.weight","ports.weight","boost.weight"} or extra:
        raise ValueError("unexpected transfer")
    if net.boost.weight.detach().count_nonzero() or net.ports.weight.detach().count_nonzero():
        raise ValueError("non-neutral transfer")

"""Several current passes over one live signed conductance matrix.

The three regions share a 192-current return path. No token replay, test-time
scoring or task input. Crossbar and Parallel differ in one source for that
return path. All quantities needed to continue are in the returned state.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from book_cell import Rail,norm
from book_pledge import speakers
from book_scan import scan


class Crossbar(Rail):
    regions=3
    rows=32
    width=64

    def __init__(self,size="medium",fast=True,feedback=True):
        super().__init__(size,fast)
        self.fast=fast
        self.feedback=feedback
        self.cycles=4
        self.disconnected=False
        n=self.regions*self.rows
        m=self.regions*self.width
        self.sent=nn.Linear(self.d,n,bias=False)
        self.rate=nn.Linear(self.d,n,bias=False)
        self.lag=nn.Parameter(torch.linspace(-4.,-1.,n))
        self.load=nn.Linear(self.d,m,bias=False)
        self.start=nn.Linear(self.d,n,bias=False)
        self.returning=nn.Linear(m,n,bias=False)
        self.coupling=nn.Linear(self.d,2,bias=False)
        self.spread=nn.Linear(m,self.d,bias=False)
        for op in (self.sent,self.rate,self.load,self.start,self.returning):
            nn.init.normal_(op.weight,std=.8/math.sqrt(op.in_features))
        nn.init.zeros_(self.spread.weight)
        nn.init.zeros_(self.coupling.weight)

    def initial(self,n):
        w=self.embedding.weight
        return super().initial(n)+((w.new_zeros(n,self.regions*self.rows*self.width),
                                    w.new_zeros(n,1)),)

    def lay(self,v,old,stim,tokens,bank):
        prior,listener=bank
        side=speakers(tokens,listener)
        active=(side>0.)&(tokens>=8)
        delayed=torch.cat((old[:,None],v[:,:-1]),1)
        key=torch.tanh(self.sent(delayed).float())
        # Magnitude chooses how far to charge. Sign chooses the rail.
        current=key*torch.sigmoid(self.rate(v).float()+self.lag)*active[:,:,None]
        hold=1.-current.abs()
        hold=hold.masked_fill((tokens==0)[:,:,None],0.)
        hold=hold.unsqueeze(-1).expand(-1,-1,-1,self.width).flatten(2)
        content=self.load(v).float()+stim[...,:self.regions*self.width]
        value=torch.tanh(.66*norm(content))
        value=value.unflatten(-1,(self.regions,self.width))
        charge=current.unflatten(-1,(self.regions,self.rows))
        update=(charge.unsqueeze(-1)*value.unsqueeze(-2)).flatten(2)
        history=scan(hold,update,prior,self.fast)
        return history,(history[:,-1].contiguous(),side[:,-1:].contiguous())

    def pass_current(self,history,source):
        # Simultaneous regions share the same conductances on each pass.
        # The applied drive is held constant. Every row competes with its
        # peers through a common shunt. Signed rails allow cancellation.
        b,t,c=history.shape
        weight=history.reshape(-1,self.rows,self.width)
        initial=self.start(source).float()
        fixed=source[...,:self.regions*self.width]
        drive=initial
        output=None
        for j in range(self.cycles):
            if j:
                signal=output if self.feedback else fixed
                drive=initial+self.returning(signal).float()
            x=torch.tanh(drive).reshape(-1,1,self.rows)
            x=x*torch.rsqrt(.5+x.square().sum(-1,keepdim=True))
            y=torch.bmm(x,weight).float().reshape(b,t,-1)
            y=torch.tanh(y*torch.rsqrt(.02+y.square().mean(-1,keepdim=True)))
            output=y if j==0 else .25*output+.75*y
        return torch.zeros_like(output) if self.disconnected else output

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        reset=tokens.eq(0).unsqueeze(-1)
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        raw=norm(x)
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-1],strict=True)):
            if i==2:
                bank,tail=self.lay(norm(x),pair[1],raw,tokens,previous[-1])
            if i==self.depth-1:
                v=norm(x)
                y=self.pass_current(bank,v)
                inner,final=torch.tanh(self.coupling(v).float()).chunk(2,-1)
                direct=F.pad(y,(0,self.d-self.regions*self.width))
                x=x+self.spread(y).float()+inner*direct
            x,pair=layer(x,pair,reset)
            states.append(pair)
        return norm(x)+3.*final*direct,tuple(states)+(tail,)


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Crossbar or net.d!=prior.d:
        raise ValueError("parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if extra or set(missing)!={"sent.weight","rate.weight","load.weight","start.weight","lag",
                              "returning.weight","coupling.weight","spread.weight"}:
        raise ValueError("unexpected transfer")
    if net.coupling.weight.count_nonzero().item() or net.spread.weight.count_nonzero().item():
        raise ValueError("non-neutral port")

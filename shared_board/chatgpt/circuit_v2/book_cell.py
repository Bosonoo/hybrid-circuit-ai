"""Lexical contacts for the V2 circuit. A direct symbol port during pretraining.

One bank of voltages and one delayed drive per layer. No retrieved prompt,
external state, self-attention, task selector or sampling-time teacher.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from book_scan import scan


VOCAB=4096
SIZES={"small":(256,6),"medium":(448,8),"large":(640,12)}


def norm(x):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-5)


class Contacts(nn.Module):
    def __init__(self,d,depth,fast):
        super().__init__()
        self.fast=fast
        self.lag=nn.Parameter(torch.linspace(-5.,1.,d))
        tau=torch.exp(torch.linspace(math.log(.3),math.log(128.),d))
        self.leak=nn.Parameter(-torch.expm1(1./tau).log())
        self.drive=nn.Linear(d,3*d,bias=False)
        self.port=nn.Linear(d,d,bias=False)
        self.mix=nn.Linear(d,4*d,bias=False)
        self.back=nn.Linear(2*d,d,bias=False)
        for m in (self.drive,self.mix):
            nn.init.normal_(m.weight,std=.72/math.sqrt(d))
        for m in (self.port,self.back):
            nn.init.normal_(m.weight,std=1/math.sqrt(depth*m.in_features))

    def forward(self,x,state,boundary):
        # Shift one normalised drive. This is a single tick delay, independent
        # of whether training happens to process a whole paragraph at once.
        v,old=state
        inp=norm(x)
        delta=torch.cat((old[:,None,:],inp[:,:-1]),dim=1)
        mixed=inp+self.lag.sigmoid()*(delta.masked_fill(boundary,0.)-inp)
        k,d,r=self.drive(mixed).float().chunk(3,-1)
        # Retention a=exp(-G) where G = softplus(-k-leak). The two rail
        # conductances are G*(1+tanh(d))/2 and G*(1-tanh(d))/2.
        # Boundary drops incoming voltage, preserving the first integration.
        a=(k+self.leak).sigmoid()
        u=(1-a)*torch.tanh(d)
        z=scan(a.masked_fill(boundary,0.),u,v,self.fast)
        x=x+self.port(norm(z)*F.silu(r)).float()
        h,p=self.mix(norm(x)).chunk(2,-1)
        x=x+self.back(F.silu(h)*p).float()
        return x,(z[:,-1].contiguous(),inp[:,-1].contiguous())


class Rail(nn.Module):
    def __init__(self,size="small",fast=True):
        super().__init__()
        d,l=SIZES[size]
        self.embedding=nn.Embedding(VOCAB,d)
        nn.init.normal_(self.embedding.weight,std=.025)
        self.d=d
        self.depth=l
        self.layers=nn.ModuleList(Contacts(d,l,fast) for _ in range(l))

    def initial(self,n):
        return tuple((self.embedding.weight.new_zeros(n,self.d),
                      self.embedding.weight.new_zeros(n,self.d)) for _ in self.layers)

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        active=tokens.eq(0).unsqueeze(-1)
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        states=[]
        for layer,pair in zip(self.layers,previous,strict=True):
            x,pair=layer(x,pair,active)
            states.append(pair)
        return norm(x),tuple(states)

    def forward(self,tokens,previous=None,current=None):
        y,states=self.sense(tokens,previous,current)
        return F.linear(y,self.embedding.weight),states


def detached(states):
    return tuple(tuple(s.detach() for s in layer) for layer in states)


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def make(kind="rail",size="small",fast=True):
    if kind=="rail":
        return Rail(size,fast)
    raise ValueError(kind)

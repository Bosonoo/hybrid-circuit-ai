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


class LinkField(nn.Module):
    """Locally programmable conductances. No history of keys or saved words.

    The signed difference of two complementary link conductances is in
    [-1,1]. A read mixes rows in parallel. In the matched control only
    the previous link value is suppressed. The learned path is identical.
    """
    def __init__(self,d,rows,fast,carry):
        super().__init__()
        self.rows=rows
        self.fast=fast
        self.carry=carry
        self.contacts=nn.Linear(d,2*rows+32+1,bias=False)
        self.pins=nn.Linear(32,d,bias=False)
        nn.init.normal_(self.contacts.weight,std=.8/math.sqrt(d))
        nn.init.zeros_(self.pins.weight)
        # Vary the relaxation rate by row without forcing any address.
        self.register_buffer("bias",torch.linspace(-3.,.75,rows))

    def forward(self,x,previous,boundary):
        n,t=x.shape[:2]
        k,q,value,g=self.contacts(norm(x)).float().split([self.rows,self.rows,32,1],-1)
        # Row-selective rate, 0 < eta < 1, learned from the same drive.
        eta=torch.sigmoid(k*2.-1.)*torch.sigmoid(g+self.bias)
        keep=(1.-eta).unsqueeze(-1).expand(-1,-1,-1,32).flatten(2)
        keep=keep.masked_fill(boundary,0.)*float(self.carry)
        equilibrium=torch.tanh(value)
        amount=(eta.unsqueeze(-1)*equilibrium.unsqueeze(-2)).flatten(2)
        links=scan(keep,amount,previous,self.fast)
        # Weighted conductance readout over local rows, independent of T.
        strength=F.softplus(q*2.).square()
        read=strength/(strength.sum(-1,keepdim=True)+.25)
        z=(links.view(n,t,self.rows,32)*read.unsqueeze(-1)).sum(-2)
        return self.pins(norm(z)).float(),links[:,-1].contiguous()


class LinkedRail(Rail):
    def __init__(self,size="small",fast=True,carry=True):
        super().__init__(size,fast)
        assert 6144%(self.depth*32)==0
        self.rows=6144//(self.depth*32)
        self.fields=nn.ModuleList(LinkField(self.d,self.rows,fast,carry) for _ in self.layers)

    def initial(self,n):
        return tuple((*p,self.embedding.weight.new_zeros(n,self.rows*32)) for p in super().initial(n))

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        active=tokens.eq(0).unsqueeze(-1)
        x=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            x=x+current
        states=[]
        for layer,field,pair in zip(self.layers,self.fields,previous,strict=True):
            # Each field and RC bank have the same source voltage.
            return_current,m=field(x,pair[2],active)
            x,(v,lag)=layer(x,pair[:2],active)
            x=x+return_current
            states.append((v,lag,m))
        return norm(x),tuple(states)


def detached(states):
    return tuple(tuple(s.detach() for s in layer) for layer in states)


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def make(kind="rail",size="small",fast=True):
    if kind in ("silt","reed","slate","quartz"):
        from book_slate import Slate
        return Slate(size,fast,kind=kind)
    if kind in ("skiff","hull","moor"):
        from book_moor import Moor
        return Moor(size,fast,kind=kind)
    if kind in ("glint","haze"):
        from book_glint import Glint
        return Glint(size,fast,selective=kind=="glint")
    if kind=="rail":
        return Rail(size,fast)
    if kind in ("live","trace"):
        return LinkedRail(size,fast,carry=kind=="live")
    if kind in ("affix","misfold"):
        from book_affix import Affix
        return Affix(size,fast,correct=kind=="affix")
    if kind in ("pin","mute"):
        from book_pin import Pin
        return Pin(size,fast,retain=kind=="pin")
    if kind in ("pledge","echocharge"):
        from book_pledge import Pledge
        return Pledge(size,fast,locked=kind=="pledge")
    if kind in ("bind","pool"):
        from book_bind import Bind
        return Bind(size,fast,selective=kind=="bind")
    if kind in ("rivet","drain"):
        from book_rivet import Rivet
        return Rivet(size,fast,retain=kind=="rivet")
    if kind in ("duet","chorus"):
        from book_duet import Duet
        return Duet(size,fast,separate=kind=="duet")
    if kind in ("cadenza","stanza"):
        from book_cadenza import Cadenza
        return Cadenza(size,fast,timed=kind=="cadenza")
    if kind in ("crossbar","parallel"):
        from book_crossbar import Crossbar
        return Crossbar(size,fast,feedback=kind=="crossbar")
    if kind in ("scrapbook","mingle"):
        from book_scrap import Scrap
        return Scrap(size,fast,divide=kind=="scrapbook")
    if kind=="pad":
        from book_pad import Pad
        return Pad(size,fast)
    if kind=="gru":
        from book_control import Matched
        return Matched(size)
    if kind=="resgru":
        from book_residual import Residual
        return Residual(size)
    raise ValueError(kind)

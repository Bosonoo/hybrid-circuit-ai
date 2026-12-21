"""CAVEAT. A line-local conductance on the existing menu, before deciding to move."""
from types import MethodType
import copy
import torch
from torch import nn
from wholeword_cell import STEPS,VALUE,signs,words

WIDTH=24
LOW=32
VERSIONS=("ordered","bag","gru")


def charges(token,alphabet):
    return (alphabet[token]*token.ne(0)[...,None]).flatten(-2)


def flow(drive,mask,bag):
    values,rates=drive.chunk(2,-1)
    rate=mask*torch.sigmoid(rates-1.5)
    inflow=rate*torch.tanh(values)
    if bag:
        # Same row parameters. Orderless weighted average in FP64. No
        # unmasked padding. Each position sees the same first-layer signal.
        mass=rate.double().sum(1).clamp_min(1.e-8)
        level=(inflow.double().sum(1)/mass).float()
        return level[:,None].expand_as(inflow)
    v=torch.zeros_like(inflow[:,0])
    path=[]
    for tick in range(drive.shape[1]):
        v=(1.-rate[:,tick])*v+inflow[:,tick]
        path.append(v)
    return torch.stack(path,1)


class Permission(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in VERSIONS:
            raise ValueError("kind")
        self.kind=kind
        self.register_buffer("signs",signs(),persistent=False)
        self.look=nn.Linear(VALUE,LOW)
        if kind=="gru":
            self.reader=nn.GRU(LOW,WIDTH,batch_first=True)
        else:
            self.first=nn.Linear(LOW,2*WIDTH)
            self.second=nn.Linear(LOW+WIDTH,2*WIDTH)
        self.end=nn.Linear(WIDTH,1)

    def forward(self,tokens):
        mask=tokens[:,:,0:1].ne(0)
        n=mask.sum(1)[:,0]
        assert bool((n>0).all()) and tokens.shape[-1]==STEPS
        assert torch.equal(mask[:,:,0],torch.arange(tokens.shape[1])[None,:]<n[:,None])
        v=self.look(charges(tokens,self.signs)).tanh()
        if self.kind=="gru":
            out=self.reader(v)[0]
        else:
            bag=self.kind=="bag"
            previous=flow(self.first(v),mask,bag)
            out=flow(self.second(torch.cat((v,previous),-1)),mask,bag)
        last=out[torch.arange(len(n)),n-1]
        return self.end(last).squeeze(-1)


def apply(old,permission):
    assert old.shape[-1]==4
    # Reallocating activation to Wait cannot invent an action, even if
    # the trained region is wrong. The usual menu threshold is unchanged.
    keep=permission.sigmoid().unsqueeze(-1)
    wait=torch.zeros_like(old)
    wait[...,2]=1.
    return old*keep+wait*(1.-keep)


def owner(port,raw):
    return words(port,raw)[2]


def scan(net,raw,h,page):
    menu,later=net.archived_scan(raw,h,page)
    if page:
        # A document cannot initiate an owner turn.
        return menu,later
    score=net.permission(owner(net.port,raw)[None])[0]
    return apply(menu,score),later


def attach(w,field):
    from afterimage_cell import Retina
    # Share frozen parameters without modifying the reference actor.
    desk=copy.copy(w.desk)
    net=copy.copy(w.net)
    net._modules=net._modules.copy()
    net.permission=field.eval().requires_grad_(False)
    net.archived_scan=net.scan
    net.scan=MethodType(scan,net)
    desk.net=net
    return Retina(desk,True)

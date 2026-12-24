"""Competing update contacts using the original projections and state size."""
from math import log
import torch
from torch import nn
import mandate_cell as base

ARMS=("pair","slow","shared","block")


def contacts(a,arm):
    if arm=="slow":return (a-log(2.)).sigmoid()
    size=6 if arm=="block"else 2
    b=a.unflatten(-1,(-1,size))
    null=torch.zeros_like(b[...,:2 if size==6 else 1])
    q=torch.softmax(torch.cat([b,null],-1),-1)[...,:size]
    if arm=="shared":q=q.mean(-1,keepdim=True).expand_as(q)
    if arm=="block":q=(q*(8/3)).clamp_max(1)
    return q.flatten(-2)


def swap(g):return g.unflatten(-1,(-1,2)).flip(-1).flatten(-2)


class Node(nn.Module):
    def __init__(self,i,arm):
        super().__init__()
        assert arm in ARMS
        original=base.create(i,"ordered")
        self.arm=arm
        self.stem=original.stem
        self.act=original.act
        self.n=sum(v.numel()for v in self.parameters())
        assert self.n==24699

    def forward(self,x,how="ordinary"):
        assert how in ("ordinary","swap")
        mask=x.any(-1).bool()
        a,v=self.stem(x.float()).chunk(2,-1)
        g=contacts(a,self.arm)
        if how=="swap":g=swap(g)
        target=v.tanh()
        p=x.new_zeros((len(x),24),dtype=torch.float32)
        for k in range(x.shape[1]):
            p=torch.where(mask[:,k,None],p+g[:,k]*(target[:,k]-p),p)
        return self.act(p)


@torch.no_grad()
def check(i,probe):
    assert probe[:,3:].sum()==0 and probe[:,:3].any(-1).all()
    a=torch.linspace(-22.,22.,24*300).reshape(30,10,24)
    errors={}
    for arm in ARMS:
        g=contacts(a,arm)
        assert (g>=0).all()and (g<=1).all()
        assert torch.equal(g,swap(swap(g)))
        if arm=="pair":
            assert (g.unflatten(-1,(12,2)).sum(-1)<=1.000001).all()
            coeff=a.clone()
            coeff[...,::2]+=1.
            assert (contacts(coeff,arm)[...,1::2]<=g[...,1::2]+1.e-6).all()
        if arm=="shared":assert torch.equal(swap(g),g)
        err=float((contacts(a*0,arm)-1/3).abs().max())
        assert err<1.e-6
        model=Node(i,arm)
        err=max(err,float((model(probe)-model(probe[:,:3])).abs().max()))
        assert err<1.e-5
        errors[arm]=err
    return errors

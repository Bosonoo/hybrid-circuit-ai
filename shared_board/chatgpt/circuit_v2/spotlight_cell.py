"""Causal request current on the 128-dimensional KEYSTONE surface.
Only training and scoring call the contribution expansion.
"""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
from book_scan import scan

D,H=128,32
DEFAULT=63/64
PARAMS=(D+1)*2*H+(D+H+1)*2
MODES=("write","both","uniform","fixed")


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.contact=nn.Linear(D,H*2)
        self.control=nn.Linear(D+H,2)
        with torch.no_grad():
            self.contact.bias[:H].zero_()
            self.contact.bias[H:].copy_(torch.linspace(-3.,1.,H))
            self.control.bias.copy_(torch.tensor([-1.,math.log(63.)]))
        assert sum(p.numel()for p in self.parameters())==PARAMS

    def initial(self,n):
        z=self.contact.weight.new_zeros
        return z(n,H),z(n,D)

    def currents(self,x,heard,clear,previous,mode,fast=False):
        assert x.ndim==3 and x.size(2)==D and heard.shape==clear.shape==x.shape[:2]
        assert mode in MODES
        value,rate=self.contact(x).float().chunk(2,-1)
        rate=rate.sigmoid()*heard.unsqueeze(-1)
        storage=scan((1.-rate).masked_fill(clear.unsqueeze(-1),0.),rate*value.tanh(),previous,fast)
        a,b=self.control(torch.cat((x,storage),-1)).float().unbind(-1)
        live=a.sigmoid()
        if mode=="write":live=live*b.sigmoid()
        if mode=="uniform":live=torch.ones_like(live)
        slow=b.sigmoid() if mode=="both" else torch.full_like(b,DEFAULT)
        g=live*heard
        r=torch.where(heard,slow,1.).masked_fill(clear,0.)
        return storage,g,r

    def forward(self,x,heard,clear,state,mode,fast=False):
        short,old=state
        short,g,r=self.currents(x,heard,clear,short,mode,fast)
        trace=scan(r.unsqueeze(-1).expand_as(x).contiguous(),(g/64).unsqueeze(-1)*x,old,fast)
        return trace,(short[:,-1].contiguous(),trace[:,-1].contiguous()),g,r


def expanded(g,r):
    # No control event or reset within a pack. Right padding has g=0 and r=1.
    future=torch.cat((r[:,1:],torch.ones_like(r[:,:1])),1)
    return g*future.flip(1).cumprod(1).flip(1)


def loss(w,labels,live):
    on=(labels==1)&live
    off=live&~on
    n=on.sum(1)
    # Log stabilisation keeps a gradient up to the limits of float32.
    positive=-(on*torch.log(w+1.e-12)).sum(1)/n.clamp_min(1)
    negative=-(off*torch.log(1.-w+1.e-7)).sum(1)/off.sum(1).clamp_min(1)
    return torch.where(n>0,.5*(positive+negative),negative).mean()


def feedback(model,x,heard,labels,mode):
    h,g,r=model.currents(x,heard,torch.zeros_like(heard),model.initial(len(x))[0],mode)
    w=expanded(g,r)
    score=loss(w,labels,heard)
    return score,w.detach()


def inspect(model,x,heard,mode):
    m,_,g,r=model(x,heard,torch.zeros_like(heard),model.initial(len(x)),mode)
    return m[:,-1],g,r

"""BALLOTBOX. Use intermediate or terminal states of the same two existing RC sweeps."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
import threader_cell

ARMS=("end","mean","focus","guide")
NEW=3302


def views(layer,x,valid):
    """Expose the already computed pair at each word. Addressing is unchanged."""
    n,t=valid.shape
    assert layer.kind=="rc" and layer.units==96 and x.shape[:2]==(n,t)
    count=valid.sum(1)
    offsets=torch.arange(t,device=x.device)
    idx=(count[:,None]-1-offsets).clamp_min(0)
    def backward(v):
        return v.gather(1,idx[:,:,None].expand(-1,-1,v.size(-1)))
    left,right=layer.left(x),layer.right(backward(x))
    last=torch.cat((left,right),-1).gather(1,(count-1)[:,None,None].expand(n,1,96)).squeeze(1)
    sites=torch.cat((left,backward(right)),-1)
    unit=(layer.site(sites)+layer.bias(last)[:,None,:]).tanh()
    words=layer.pointer(unit).squeeze(-1).masked_fill(~valid,-1.e4)
    command=layer.command(last)
    pointer=torch.cat((command[:,5:],words),1)
    return (sites,last,valid,command[:,:5]),pointer


class Vote(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.receive=nn.Linear(96,32)
        self.send=nn.Linear(32,6)
        nn.init.zeros_(self.send.weight)
        nn.init.zeros_(self.send.bias)
        assert sum(p.numel()for p in self.parameters())==NEW

    def forward(self,sites,last,valid,original,flat=False):
        v=last[:,None,:].expand_as(sites)if self.arm=="end"else sites
        offer=self.send(self.receive(v).tanh())
        raw=offer[:,:,5]
        if flat or self.arm in ("end","mean"):raw=raw*0.
        raw=raw.masked_fill(~valid,-1.e4)
        weight=raw.softmax(1)
        add=(weight[:,None]@offer[:,:,:5]).squeeze(1)
        return original+add,raw,add


class Receiver(nn.Module):
    """Drop-in replacement for Gate. No change to the existing power and addressing convention."""
    def __init__(self,layer,vote,flat=False):
        super().__init__()
        self.layer=layer
        self.vote=vote
        self.flat=flat

    @property
    def line(self):return self.layer.line

    def forward(self,x,valid):
        features,sites=views(self.layer,x,valid)
        return self.vote(*features,flat=self.flat)[0],sites

    current=threader_cell.Gate.current

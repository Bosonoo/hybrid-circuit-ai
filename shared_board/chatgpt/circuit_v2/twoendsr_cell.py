"""TWOENDSR. Two learned electrical permissions, updated at the key's arrival."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cell as base
from caesura_cell import FALL,WIDTH,D,DELAY
from twoends_cell import Echo


class Shift(Echo):
    def __init__(self,mode):
        super().__init__("both")
        assert mode in ("turn","tied","current")
        self.requires_grad_(False)
        self.mode=mode
        self.gain=nn.Linear((DELAY+1)*D,2)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        assert base.count(self.gain)==386

    def ratio(self,block):
        if self.mode=="current":block=block[...,-1:,:].expand_as(block)
        z=self.gain(block.flatten(-2))
        if self.mode=="tied":z=z.mean(-1,keepdim=True).expand_as(z)
        return 2*z.sigmoid()

    def step(self,z,x,active):
        updated=base.Bounded.step(self,z,x,active)
        m,a,_,_,r,y,_,_,history=z
        word,_,write,event=self.local(x[:,:WIDTH]*active)
        closed=x[:,WIDTH:]*active
        retain=(1.-history[:,:DELAY]).flip(1).cumprod(1).flip(1)
        past=torch.cat([y*retain.unsqueeze(-1),word[:,None]],1)
        k,v=self.ratio(past).chunk(2,-1)
        plus=(k*write)[:,:,None]*r[:,None,:]+a[:,:,None]*event[:,None,:]
        return (m+plus,(a*FALL+write*v)*(1.-closed),*updated[2:])

    def compute(self,x,n,exchange=None):
        # Same calculation, grouping independent word contributions.
        _,q=base.Bounded.signals(self,x,n)
        length=x.size(1)
        pos=torch.arange(length,device=x.device)
        x=x.masked_fill((pos[None,:]>=n[:,None])[:,:,None],0.)
        w,_,write,event=self.local(x[:,:,:WIDTH])
        seg=F.pad(x[:,:,WIDTH].long().cumsum(1)[:,:-1],(1,0))
        past=F.pad(w,(0,0,DELAY,0))
        ids=F.pad(seg,(DELAY,0),value=-1)
        context=torch.stack([past[:,j:j+length]*(ids[:,j:j+length]==seg)[...,None]
                             for j in range(DELAY+1)],2)
        gains=self.ratio(context)
        if exchange is not None:
            assert exchange.shape==gains.shape and torch.isfinite(exchange).all()
            gains=exchange
        k,v=gains.chunk(2,-1)
        diff=pos[:,None]-pos[None,:]-1
        lag=(FALL**diff.clamp_min(0).float())*(diff>=0)
        lag=lag*(seg[:,:,None]==seg[:,None,:])
        direct=torch.bmm((write*k).transpose(1,2),lag@event)
        rev=torch.bmm((lag@(write*v)).transpose(1,2),event)
        return direct+rev,q,gains

    def signals(self,x,lengths):
        return self.compute(x,lengths)[:2]

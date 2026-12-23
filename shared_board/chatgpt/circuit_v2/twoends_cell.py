"""A causal test of direction. No additional trained weights or storage."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cell as base
from caesura_cell import FALL,WIDTH

WEIGHTS={"normal":(1,0),"double":(2,0),"back":(0,1),"both":(1,1)}


class Echo(base.Bounded):
    def __init__(self,mode):
        super().__init__("both")
        self.direct,self.opposite=WEIGHTS[mode]

    def step(self,z,x,active):
        # The old rule used field 1 for an unused sum. Here it holds a
        # decaying trace of address currents. Each side meets only the past.
        out=super().step(z,x,active)
        m,a,_,_,r=z[:5]
        _,_,write,event=self.local(x[:,:WIDTH]*active)
        pause=1.-x[:,WIDTH:]*active
        add=write[:,:,None]*r[:,None,:]
        rev=a[:,:,None]*event[:,None,:]
        return (m+self.direct*add+self.opposite*rev,(FALL*a+write)*pause,*out[2:])

    def signals(self,x,lengths):
        m,q=super().signals(x,lengths)
        if not self.opposite:return m*self.direct,q
        pos=torch.arange(x.size(1),device=x.device)
        x=x.masked_fill((pos[None,:]>=lengths[:,None])[:,:,None],0.)
        _,_,write,event=self.local(x[:,:,:WIDTH])
        segment=F.pad(x[:,:,WIDTH].long().cumsum(1)[:,:-1],(1,0))
        delta=pos[:,None]-pos[None,:]-1
        lag=(FALL**delta.clamp_min(0).float())*(delta>=0)
        lag=lag*(segment[:,:,None]==segment[:,None,:])
        previous=torch.matmul(lag,write)
        reverse=torch.bmm(previous.transpose(1,2),event)
        return self.direct*m+self.opposite*reverse,q


def make(i,mode):
    if mode in ("pooled","gru"):return base.make(i,mode)
    return Echo(mode)

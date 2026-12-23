"""WORDMARK. Commit a key on the next actual contact."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cell as base
from caesura_cell import FALL,WIDTH,DELAY
from twoendsr_cell import Shift


class Delay(Shift):
    def __init__(self,mode):
        assert mode in ("next","short","tied")
        super().__init__("tied"if mode=="tied"else "turn")
        self.mode=mode

    def step(self,z,x,active):
        updated=base.Bounded.step(self,z,x,active)
        m,a,b,_,r,y,p,_,history=z
        word,_,_,event=self.local(x[:,:WIDTH]*active)
        # y and p are existing queues of word and key currents, oldest first.
        write=self.write(y[:,-1]).sigmoid()[:,:1]*p[:,-1]
        keep=1.-history[:,:DELAY]
        after=word*keep[:,2:3]if self.mode!="short"else y[:,2]
        context=torch.stack((y[:,0]*keep[:,0:1]*keep[:,1:2],
                             y[:,1]*keep[:,1:2],y[:,2],after),1)
        k,v=self.ratio(context).chunk(2,-1)
        # b stores the trace *before* the previous word. Direction k links
        # to that trace and v can affect this word and later ones.
        lingering=(a+write*v)*keep[:,2:3]
        plus=(k*write)[:,:,None]*b[:,None,:]+lingering[:,:,None]*event[:,None,:]
        return (m+plus,lingering*FALL,r,*updated[3:])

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
        # Vectorise the delayed deposits for training. The last contact
        # is flushed by silence. A period cuts access to the next word.
        after=F.pad(w[:,1:],(0,0,0,1))*(1.-x[:,:,WIDTH:])
        if self.mode=="short":after=w
        context=torch.cat((context[:,:,1:],after[:,:,None]),dim=2)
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

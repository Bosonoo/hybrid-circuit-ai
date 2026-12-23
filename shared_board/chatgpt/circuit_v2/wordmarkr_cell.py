"""Frozen WORDMARKR. Delay a directional write until the query queue empties."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caesura_cell as base
from caesura_cell import FALL,D,DELAY,WIDTH
from wordmark_cell import Delay


class Late(Delay):
    def __init__(self,mode):
        super().__init__("next")
        assert DELAY==3 and mode in ("first","second","third","sum","compete")
        self.mode=mode

    def prefix(self,y):
        return F.linear(y.flatten(-2),self.gain.weight[:,:3*D],self.gain.bias)

    def finish(self,prefix,following):
        evidence=F.linear(following,self.gain.weight[:,3*D:])
        if self.mode=="sum":late=evidence.sum(-2)
        elif self.mode=="compete":
            # Compare two signed contributions. Identity and direction unknown.
            gap=(evidence[...,0]-evidence[...,1]).abs()
            index=gap.argmax(-1,keepdim=True).unsqueeze(-1)
            late=evidence.gather(-2,index.expand(*index.shape[:-1],2)).squeeze(-2)
        else:late=evidence[...,("first","second","third").index(self.mode),:]
        return 2.*(prefix+late).sigmoid()

    def step(self,z,x,active):
        m,a,b,n,r,y,p,q,history=z
        word,key,_,_=self.local(x[:,:WIDTH]*active)
        cut=x[:,WIDTH:]*active
        open_=1.-history[:,:3]
        past=torch.stack((y[:,1]*open_[:,1:2]*open_[:,2:3],y[:,2]*open_[:,2:3],word),1)
        prefix=self.prefix(past)
        group=torch.cat((y,word[:,None]),1)
        contact=group*F.pad(open_.cumprod(1),(1,0),value=1.).unsqueeze(-1)
        relevant=self.take(contact.flatten(1)).sigmoid()*p[:,0]
        # b used to hold the preceding trace. Store 3 x 2 pending logits
        # there. r now evolves concurrently with the matured write.
        f,g=self.finish(b[:,:2],contact[:,1:]).chunk(2,-1)
        w=y[:,0]
        alpha,beta=self.write(w).sigmoid().chunk(2,-1)
        deposit=alpha*p[:,0]
        event=beta*self.event(w).tanh()
        add=(f*deposit)[:,:,None]*r[:,None,:]+a[:,:,None]*event[:,None,:]
        forward=(a*FALL+deposit*g)*open_[:,:1]
        trace=(r*FALL+event)*open_[:,:1]
        pending=F.pad(torch.cat((b[:,2:6],prefix),1),(0,b.size(1)-6))
        return (m+add,forward,pending,n+active,trace,group[:,1:],
                torch.cat((p[:,1:],key[:,None]),1),q+relevant,
                torch.cat((history[:,1:3],cut,cut),1))

    def compute(self,x,n,exchange=None):
        _,q=base.Bounded.signals(self,x,n)
        length=x.size(1)
        pos=torch.arange(length,device=x.device)
        x=x.masked_fill((pos[None,:]>=n[:,None])[:,:,None],0.)
        w,_,write,event=self.local(x[:,:,:WIDTH])
        seg=F.pad(x[:,:,WIDTH].long().cumsum(1)[:,:-1],(1,0))
        ids=F.pad(seg,(2,3),value=-1)
        words=F.pad(w,(0,0,2,3))
        block=torch.stack([words[:,j:j+length]*(ids[:,j:j+length]==seg)[...,None]
                         for j in range(6)],2)
        gains=self.finish(self.prefix(block[:,:,:3]),block[:,:,3:])
        if exchange is not None:
            assert gains.shape==exchange.shape and torch.isfinite(exchange).all()
            gains=exchange
        k,v=gains.chunk(2,-1)
        diff=pos[:,None]-pos[None,:]-1
        lag=(FALL**diff.clamp_min(0).float())*(diff>=0)
        lag=lag*(seg[:,:,None]==seg[:,None,:])
        direct=torch.bmm((write*k).transpose(1,2),lag@event)
        rev=torch.bmm((lag@(write*v)).transpose(1,2),event)
        return direct+rev,q,gains

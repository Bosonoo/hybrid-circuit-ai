"""CAESURA. Hold accumulated state as a boundary closes a local circuit."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wickerr_cell as earlier
from wicker_cell import D,R,DELAY,FALL,WIDTH,count,Native
from caesura_cases import ARMS


class Bounded(Native):
    def __init__(self,kind):
        super().__init__("pool"if kind=="pooled"else "links")
        self.take=earlier.Window(*list(self.take.children()))
        self.cross=kind=="late"
        self.limit=kind!="memory"
        self.restart=kind!="query"

    def signals(self,x,lengths):
        batch,t,_=x.shape
        pos=torch.arange(t,device=x.device)
        valid=pos[None,:]<lengths[:,None]
        x=x.masked_fill(~valid[...,None],0.)
        y,key,write,event=self.local(x[:,:,:WIDTH])
        # A mark AFTER a word only affects the next word and beyond.
        cut=x[:,:,WIDTH].bool()
        if self.cross:cut=F.pad(cut[:,:-1],(1,0))
        segment=F.pad(cut.long().cumsum(1)[:,:-1],(1,0))
        diff=pos[:,None]-pos[None,:]-1
        lag=(FALL**diff.clamp_min(0).float())*(diff>=0)
        if self.restart:
            lag=lag*(segment[:,:,None]==segment[:,None,:])
        recent=torch.matmul(lag,event)*valid[...,None]
        matrix=torch.bmm(write.transpose(1,2),recent)
        after=F.pad(y,(0,0,0,DELAY))
        ids=F.pad(segment,(0,DELAY),value=-1)
        words=[after[:,j:j+t]for j in range(DELAY+1)]
        if self.limit:
            words=[v*(segment==ids[:,j:j+t]).unsqueeze(-1)for j,v in enumerate(words)]
        near=torch.cat(words,-1)
        q=(self.take(near).sigmoid()*key).sum(1)
        m=self.joined(matrix,write.sum(1),recent.sum(1),lengths[:,None].float())
        return m,q

    def initial(self,n):
        z=super().initial(n)
        turn=self.eye.weight.new_zeros(n,DELAY+1)
        return (*z,turn)

    def step(self,z,x,active):
        m,a,b,n,r,y,p,q,history=z
        word,key,write,event=self.local(x[:,:WIDTH]*active)
        stop=x[:,WIDTH:]*active
        cut=history[:,-1:]if self.cross else stop
        values=torch.cat((y,word[:,None]),1)
        if self.limit:
            opened=1.-history[:,:DELAY]
            keep=F.pad(opened.cumprod(1),(1,0),value=1.)
            values=values*keep.unsqueeze(-1)
        next_keys=torch.cat((p,key[:,None]),1)
        next_words=torch.cat((y,word[:,None]),1)
        inquiry=q+self.take(values.flatten(1)).sigmoid()*p[:,0]
        trace=r*FALL+event
        if self.restart:trace=trace*(1.-cut)
        window=torch.cat((history[:,1:DELAY],cut,stop),1)
        return (m+write[:,:,None]*r[:,None,:],a+write,b+r*active,n+active,trace,
                next_words[:,1:],next_keys[:,1:],inquiry,window)

    def stream(self,x,lengths):
        z=self.initial(len(x))
        blank=x.new_zeros(len(x),WIDTH+1)
        for j in range(x.size(1)+DELAY):
            z=self.step(z,x[:,j]if j<x.size(1)else blank,(j<lengths[:,None]).float())
        m,a,b,n,_,_,_,q,_=z
        return self.read(self.joined(m,a,b,n),q)


def make(i,kind):
    assert i in (1,2,3)and kind in ARMS
    if kind!="gru":
        torch.manual_seed(earlier.INIT+i)
        return Bounded(kind)
    v=earlier.make(i,"gru")
    with torch.no_grad():
        layer=nn.Linear(WIDTH+1,D)
        layer.weight.copy_(F.pad(v.eye.weight,(0,1)))
        layer.bias.copy_(v.eye.bias)
        v.eye=layer
    return v

"""Two 24-cell spelling contacts sharing a single competitive binding.

The complete memory is 16*(48+66+1)=1,840 scalars out of 2,160. An exact
hit on one of the two spelling projections cannot by itself trigger a read.
"""
import torch
from torch.nn import functional as F
from alias_memory import BINS,ROWS,SIZE,target
from local_word import decode


def contacts(x):
    return torch.cat([F.normalize(x[:,j:j+ROWS],dim=1,eps=1.e-5)
                      for j in (0,ROWS)],1)


N=16
W=ROWS+SIZE
LIMIT=N*(W+1)
assert LIMIT<=ROWS*SIZE


def unpack(w):
    v=w.flatten(1)
    return v[:,:N*W].unflatten(1,(N,W)),v[:,N*W:LIMIT],v[:,LIMIT:]


def rate(keys,rows):
    # Independent agreement, not an average that can hide a mismatch.
    early=(keys[...,:ROWS]*rows[...,:ROWS]).sum(-1)
    later=(keys[...,ROWS:2*ROWS]*rows[...,ROWS:2*ROWS]).sum(-1)
    return torch.minimum(early,later)


class Twin:
    n=N
    crossing=.95
    protect=True

    def empty(self,x):
        return x.new_zeros((x.shape[0],ROWS,SIZE))

    def match(self,w,key):
        rows,_,_=unpack(w)
        value,index=rate(key[:,None],rows).max(1,keepdim=True)
        return value>=self.crossing,index,value

    def acquire(self,w,key,rgb,write,read):
        rows,credit,spare=unpack(w)
        hit,index,_=self.match(w,key)
        pos=torch.where(hit,index,credit.argmin(1,keepdim=True))
        selection=pos==torch.arange(N,device=w.device)
        deposit=write&selection
        replacement=torch.cat((key[:,:ROWS],target(key[:,ROWS:],rgb)),1)
        contents=torch.where(deposit[:,:,None],replacement[:,None],rows)
        # A read has no effect on the key or the associated light.
        touch=read&hit&~write
        value=torch.where(write,credit*.95,credit)
        value=torch.where(deposit|(touch&selection),1.,value)
        return torch.cat((contents.flatten(1),value,spare),1).reshape_as(w)

    def response(self,w,key):
        rows,_,_=unpack(w)
        present,index,value=self.match(w,key)
        out=rows.gather(1,index[:,:,None].expand(-1,1,W))[:,0,ROWS:]
        return decode(out,present,value)

    def many(self,w,key):
        rows,_,_=unpack(w)
        peak,index=rate(key[:,:,None],rows[:,None]).max(2,keepdim=True)
        signal=rows.gather(1,index.expand(-1,-1,W))[:,:,ROWS:]
        return decode(signal,peak>=self.crossing,peak)

"""Local addressed personal currents. No names, palette or episode labels.

As for the distributed baseline, a contact is a unit spelling vector and
the observation is analog light. Competition allocates one writable row.
A confirmed change can replace its value. A permitted read can refresh
usage but cannot alter the spelling or light.
"""
from typing import NamedTuple
import torch
from alias_memory import BINS,ROWS,SIZE,target


class Field(NamedTuple):
    n:int=16
    crossing:float=.95
    protect:bool=True

    @property
    def depth(self):
        return max(ROWS,self.n+1)

    def empty(self,x):
        assert 1<=self.n<=SIZE
        return x.new_zeros((x.shape[0],self.depth,SIZE))

    def match(self,w,key):
        """Batched contacts. Indices remain local to this tick."""
        scores=(w[:,:self.n,:ROWS]*key[:,None]).sum(2)
        value,index=scores.max(1,keepdim=True)
        return value>=self.crossing,index,value

    def acquire(self,w,key,rgb,write,read):
        # All gates, including the usage feedback, are per stream.
        assert w.shape[1:]==(self.depth,SIZE)
        present,index,_=self.match(w,key)
        charge=w[:,self.n,:self.n]
        position=torch.where(present,index,charge.argmin(1,keepdim=True))
        win=position==torch.arange(self.n,device=w.device)
        deposit=win&write
        key_and_light=torch.where(deposit[:,:,None],target(key,rgb)[:,None],w[:,:self.n])
        # Finite history. Only depositions age older rows. Only valid uses
        # reinforce a row, and only in the protected arm.
        touch=(present&read&~write) if self.protect else torch.zeros_like(read)
        use=torch.where(write,charge*.95,charge)
        use=torch.where(deposit|(touch&win),1.,use)
        spare=torch.cat((use,w[:,self.n,self.n:]),1)
        return torch.cat((key_and_light,spare[:,None],w[:,self.n+1:]),1)

    def response(self,w,key):
        present,index,value=self.match(w,key)
        signal=w.gather(1,index[:,:,None].expand(-1,1,SIZE))[:,0]
        return decode(signal,present,value)

    def many(self,w,key):
        # All tests in a single array. Equivalent to repeating response.
        peak,where=(key[:,:,None]*w[:,None,:self.n,:ROWS]).sum(3).max(2,keepdim=True)
        signal=w.gather(1,where.expand(-1,-1,SIZE))
        return decode(signal,peak>=self.crossing,peak)


def decode(signal,hit,affinity):
    b=signal[...,ROWS:].unflatten(-1,(3,BINS))
    strength=b.amax(-1).amin(-1,keepdim=True)
    visible=hit&(strength>=.55)
    heat=b.clamp_min(0.).pow(4)
    axis=torch.linspace(0.,1.,BINS,device=b.device)
    spectrum=(heat*axis).sum(-1)/heat.sum(-1).clamp_min(1.e-6)
    return visible,spectrum,affinity,strength

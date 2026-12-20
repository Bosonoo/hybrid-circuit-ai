"""LIGATURE. A transient within-word electrical pathway for the direct reader."""
import math

import torch
from torch import nn
import torch.nn.functional as F

WIDTH=96
VALUE=64
SEED=7460091
BODIES=("muted","last","prefix","wrong")
ARMS=(*BODIES,"swap")
THRESHOLD=.55
GAIN=32.
COUPLING=.85
OFFSET=8


def signs(n,d,rng):
    v=torch.randint(0,2,(n,d),generator=rng)
    return (v.float()*2-1)*(1./math.sqrt(d))


def wiring(codec):
    count=codec.get_vocab_size()+OFFSET
    raw=[""]*OFFSET+[codec.decode([i]) for i in range(count-OFFSET)]
    words=[s[1:] if s.startswith(" ") else s for s in raw]
    letters=torch.tensor([v.isalpha() and v.isascii() for v in words],dtype=torch.bool)
    join=letters & torch.tensor([not s.startswith(" ") for s in raw],dtype=torch.bool)
    groups={x:i for i,x in enumerate(sorted(set(words)))}
    rng=torch.Generator().manual_seed(SEED)
    keys=signs(len(groups),WIDTH,rng)[[groups[x] for x in words]]
    keys=keys*letters[:,None]
    values=signs(count+1,VALUE,rng)
    return keys,values,letters,join


class Ligature(nn.Module):
    def __init__(self,body,codec):
        super().__init__()
        self.body=body
        for name,x in zip(("keys","values","letters","join"),wiring(codec),strict=True):
            self.register_buffer(name,x,persistent=False)
        self.mode="muted"

    def initial(self,n):
        return self.body.initial(n)+(self.silent(n),)

    def silent(self,n):
        return (self.keys.new_zeros(n,WIDTH*VALUE),self.keys.new_zeros(n,WIDTH),
                self.keys.new_zeros(n,1))

    def tick(self,symbol,previous):
        bank,prefix,role=previous
        active=prefix.square().sum(1,keepdim=True)>.5
        linked=self.join[symbol,None]&active
        user=(role==1)&active
        live=bank.view(-1,WIDTH,VALUE)
        # Read the old route for the write residual. The new contact is
        # already present. There is never a look ahead to a future contact.
        dest=torch.where(linked,self.values[symbol],self.values[-1:])
        correction=dest-torch.bmm(prefix[:,None,:],live).squeeze(1)
        update=prefix[:,:,None]*(correction*user)[:,None,:]
        bank=(live+update).flatten(1).masked_fill(symbol[:,None]==0,0.)
        strength=0. if self.mode=="last" else COUPLING
        prefix=F.normalize(self.keys[symbol]+linked*(strength*prefix.roll(1,1)),dim=-1)
        role=torch.where(symbol[:,None]<OFFSET,
                         torch.where((symbol[:,None]==1)|(symbol[:,None]==2),
                                     symbol[:,None].float(),0.),role)
        read=prefix.roll(37,1) if self.mode=="wrong" else prefix
        light=torch.bmm(read[:,None,:],bank.view(-1,WIDTH,VALUE)).squeeze(1)
        return light*((role==2)&self.letters[symbol,None]),(bank,prefix,role)

    def currents(self,light):
        positive=F.relu(F.linear(light,self.values)-THRESHOLD)
        drive=(positive[...,:-1]-positive[...,-1:])*self.join
        return drive*(0. if self.mode=="muted" else GAIN)

    def forward(self,tokens,previous=None,current=None):
        if self.mode not in BODIES:
            raise ValueError(self.mode)
        raw,s=self.body(tokens,None if previous is None else previous[:-1],current)
        link=self.silent(len(tokens)) if previous is None else previous[-1]
        lights=[]
        for tok in tokens.unbind(1):
            x,link=self.tick(tok,link)
            lights.append(x)
        return raw+self.currents(torch.stack(lights,dim=1)),s+(link,)


def exchange(state):
    bank,prefix,role=state[-1]
    donor=torch.arange(len(bank),device=bank.device)^1
    return state[:-1]+((bank[donor],prefix,role),)

"""A bounded bank of complementary conductances in the lexical cascade.

The value drive comes from a fixed subset of the CURRENT sensory electrodes.
A learnt combination of earlier-layer currents chooses where and how much
to write. The upper layer addresses these links on its own. Re-reading does
not require past words, a cache of old queries, or a second sequence model.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from book_cell import Rail,norm
from book_scan import scan


class Pin(Rail):
    rows=24
    width=256

    def __init__(self,size="small",fast=True,retain=True):
        super().__init__(size,fast)
        self.fast=fast
        self.retain=retain
        self.program=nn.Linear(self.d,self.rows,bias=False)
        self.address=nn.Linear(self.d,self.rows,bias=False)
        self.enable=nn.Linear(self.d,1,bias=False)
        self.shift=nn.Parameter(torch.linspace(-4.,1.,self.d))
        self.phase=nn.Parameter(torch.linspace(-3.5,.5,self.rows))
        nn.init.normal_(self.program.weight,std=1./math.sqrt(self.d))
        nn.init.normal_(self.address.weight,std=1./math.sqrt(self.d))
        # The port is neutral at attachment. Other projections are live and
        # receive gradients when the port moves away from zero.
        nn.init.zeros_(self.enable.weight)

    def initial(self,n):
        tail=(self.embedding.weight.new_zeros(n,self.width*self.rows),)
        return super().initial(n)+(tail,)

    def source(self,stim,tokens):
        return stim[...,:self.width]

    def sense(self,tokens,previous=None,current=None):
        if previous is None:
            previous=self.initial(len(tokens))
        boundary=tokens.eq(0).unsqueeze(-1)
        stim=self.embedding(tokens)*math.sqrt(self.d)
        if current is not None:
            stim=stim+current
        x=stim
        states=[]
        for i,(layer,pair) in enumerate(zip(self.layers,previous[:-1],strict=True)):
            if i==2:
                # The preceding layer already stores its one-tick delay.
                # Include that delayed drive without a second history.
                inp=norm(x)
                prior=torch.cat((pair[1][:,None,:],inp[:,:-1]),1)
                drive=inp+self.shift.sigmoid()*(prior.masked_fill(boundary,0.)-inp)
                eta=torch.sigmoid(2.*self.program(drive).float()+self.phase)
            x,pair=layer(x,pair,boundary)
            states.append(pair)
        x=norm(x)
        # The paired conductances g+ = (1+w)/2 and g- = (1-w)/2
        # sum to one. A row relaxes independently toward the new drive.
        voltage=torch.tanh(.62*norm(self.source(stim,tokens)))
        keep=(1.-eta).masked_fill(boundary,0.)*float(self.retain)
        keep=keep.unsqueeze(-1).expand(-1,-1,-1,self.width).flatten(2)
        delta=(eta.unsqueeze(-1)*voltage.unsqueeze(-2)).flatten(2)
        memory=scan(keep,delta,previous[-1][0],self.fast)
        # Conductance competition across 24 physical rows, constant in time.
        strength=F.softplus(2.*self.address(x).float()).square()
        charge=strength/(strength.sum(-1,keepdim=True)+.25)
        n,t=tokens.shape
        mixed=(charge.unsqueeze(-1)*memory.view(n,t,self.rows,self.width)).sum(-2)
        effect=3.*torch.tanh(self.enable(x).float())*norm(mixed)
        output=x+F.pad(effect,(0,self.d-self.width))
        return output,tuple(states)+((memory[:,-1].contiguous(),),)


def transplant(net,prior):
    """Allow exactly the parent rail, no quiet omission of inherited tensors."""
    if type(prior) is not Rail or not isinstance(net,Pin) or prior.d!=net.d:
        raise ValueError("parent architecture")
    missing,unexpected=net.load_state_dict(prior.state_dict(),strict=False)
    if unexpected or set(missing)!={"program.weight","address.weight","enable.weight","shift","phase"}:
        raise ValueError("unmatched coefficients")
    if net.enable.weight.count_nonzero().item()!=0:
        raise ValueError("port already live")

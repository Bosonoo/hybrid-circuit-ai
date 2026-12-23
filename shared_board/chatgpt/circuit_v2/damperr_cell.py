"""DAMPERR. Input adjustment of the original permission currents.

The recurrence below follows penrest_cell.Onset, including the serial test.
Only the learned adjustment is new. The caller passes a visible context.
"""
import torch
from torch import nn
from torch.nn import functional as F
from penrest_cell import D,WIDTH,COUNT

RANK=8
EXTRA=(WIDTH+D)*RANK


class Local(nn.Module):
    def __init__(self,original,seed):
        super().__init__()
        self.original=original.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(731157+seed)
            self.inward=nn.Embedding(WIDTH,RANK,padding_idx=0)
            self.outward=nn.Linear(RANK,D,bias=False)
            nn.init.zeros_(self.outward.weight)
        assert sum(p.numel()for p in self.parameters())==COUNT+EXTRA
        assert sum(p.numel()for p in self.parameters()if p.requires_grad)==EXTRA

    def forward(self,ids,context,serial=False):
        net=self.original
        mask=ids.ne(0)
        n=mask.long().sum(1)
        assert int(n.min())>0
        if net.arm=="bag":
            # Canonical sort keeps counts, removes all evidence of word order.
            ids=ids.sort(1,descending=True).values
        shift=self.outward(self.inward(ids))
        assert context.shape==(len(ids),)
        e=(net.wire(ids)+shift*context[:,None,None]).tanh()
        if net.arm=="gru":
            z,_=net.loop(e)
            return net.out(z[torch.arange(len(n)),n-1])
        pair=torch.cat((F.pad(e[:,:-1],(0,0,1,0)),e),-1)
        drive,logits=net.local(pair).chunk(2,-1)
        weight=.7*logits.neg().sigmoid()*mask[:,:,None]
        source=drive.tanh()*weight
        if serial:
            y=torch.zeros_like(source[:,0])
            for t in range(e.size(1)):
                y=y*(1-weight[:,t])+source[:,t]
        else:
            # Integral of the same held conductances, zero charge on padding.
            decay=torch.log1p(-weight).flip(1).cumsum(1).flip(1)
            y=(source*F.pad(decay[:,1:],(0,0,0,1)).exp()).sum(1)
        return net.out(net.normal(y+net.reduce(net.expand(y).tanh()).tanh()))

"""WRITEWAYR. A short return from the writer's existing incoming request voltages."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import book_cell
from writeway_cell import WIDTH,THRESHOLD,old,pick
from letterboxr_cell import inputs

SIZE=4227
COMPARE=4233


def contact(net,pieces):
    # Identical to longview_cell.Goal at the input to its lag. Use this
    # factor only in training and matched diagnostics. Hand sees the live drive.
    return net.goal.contacts(book_cell.norm(net.embedding(pieces)*math.sqrt(net.d))).float()


def signals(net,seq):
    # Compact exact-length table for frozen practice. Padding is never
    # advanced and token zero here is a mask, not an input to the model.
    ids=inputs(seq)
    levels=contact(net,torch.arange(net.embedding.num_embeddings))
    assert torch.isfinite(levels).all()
    return levels,ids


class Current(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="gru":
            self.recur=nn.GRU(WIDTH,10,batch_first=True)
            n=10
        else:
            assert kind=="actual"
            n=16
            self.drive=nn.Linear(WIDTH,n*2)
            self.feedback=nn.Parameter(torch.zeros(3,n))
            with torch.no_grad():
                self.drive.bias[:n].copy_(torch.linspace(-3.,1.,n))
        self.returning=nn.Linear(n,3)
        nn.init.zeros_(self.returning.weight)
        nn.init.zeros_(self.returning.bias)
        assert sum(x.numel() for x in self.parameters())==(COMPARE if kind=="gru" else SIZE)

    def tick(self,incoming,z):
        rate,value=incoming.chunk(2,-1)
        a,b,c=self.feedback.unbind(0)
        rate=rate+a*z
        goal=value+b*z+c*z.roll(1,-1)
        return z+rate.sigmoid()*(goal.tanh()-z)

    def unfold(self,x,mask):
        assert x.shape[:2]==mask.shape and x.shape[-1]==WIDTH and mask[:,0].all()
        if self.kind=="gru":
            y,_=self.recur(x)
            return y[torch.arange(len(x)),mask.long().sum(1)-1]
        h=x.new_zeros(len(x),16)
        for item,active in zip(self.drive(x).unbind(1),mask.unbind(1),strict=True):
            h=torch.where(active[:,None],self.tick(item,h),h)
        return h

    def forward(self,x,mask):
        return self.returning(self.unfold(x,mask))

    def current(self,front):
        assert front.ndim==3
        return self(front,torch.ones_like(front[:,:,0],dtype=torch.bool))

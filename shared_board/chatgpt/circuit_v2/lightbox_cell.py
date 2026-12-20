"""The visual contact current replacing the angular projection inside the RGB tick.

The old matrix takes 129 contacts (one blank and 128 normalized samples)
to two sets of 95 charges. Both new wirings share that interface.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIRES=("local","scrambled")
OLD="old"
SEED=8141801


class Light(nn.Module):
    def __init__(self,seed,wire):
        super().__init__()
        assert wire in WIRES
        g=torch.Generator().manual_seed(SEED+900+seed)
        order=torch.randperm(128,generator=g) if wire=="scrambled" else torch.arange(128)
        self.register_buffer("order",order)
        self.first=nn.Conv2d(1,12,3,padding=1)
        self.second=nn.Conv2d(12,24,3,padding=1)
        self.bus=nn.Linear(192,96)
        self.out=nn.Linear(96,95)

    def forward(self,s):
        # The old blank contact is redundant when all light is zero.
        # Keep gain and integration the same on the two sets of wires.
        x=4.*s[:,:128].index_select(1,self.order).reshape(len(s),1,16,8)
        x=F.max_pool2d(torch.tanh(self.first(x)),2)
        x=F.max_pool2d(torch.tanh(self.second(x)),2)
        y=torch.tanh(self.bus(x.flatten(1)))
        return self.out(y)


class Projection:
    """Reuse the old matrix interface. It receives the current glyphs only."""
    __array_priority__=1000
    def __init__(self,cell):
        self.cell=cell.eval()

    @torch.no_grad()
    def __rmatmul__(self,x):
        assert x.ndim==2 and x.shape[1]==129
        values=torch.from_numpy(np.asarray(x,dtype=np.float32))
        out=self.cell(values).numpy()
        return np.concatenate((out,out),axis=1)

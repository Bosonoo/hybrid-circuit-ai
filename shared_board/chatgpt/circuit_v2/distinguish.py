"""Lateral inhibition between the four existing window conductances."""
import torch
from torch import nn
from torch.nn import functional as F
from desk import responsive
from width import Width


def lateral(x):
    v=responsive(x)
    # The downstream receptor has slope 4. The largest response and
    # exact ties never change. The weaker contacts can only lose drive.
    return x-.25*(v.amax(1,keepdim=True)-v)


class Competition(nn.Module):
    def __init__(self,source):
        super().__init__()
        assert source.bias is None and source.out_features==4
        self.weight=source.weight

    def forward(self,x):
        return lateral(F.linear(x,self.weight))


class Distinguish(Width):
    def __init__(self,seed):
        super().__init__(seed)
        # Inherit the same small learned projection without advancing
        # the random stream or constructing a second surface classifier.
        assert type(self.surroundings) is nn.Linear
        self.surroundings=Competition(self.surroundings)

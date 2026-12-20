"""One change to the width of the existing rolling bank and a matched mask."""
import torch
from torch import nn
from refrain_cell import Refrain
from loft_cases import CAPACITIES


def latest(mask,k):
    # Active inputs are in chronological order, including on a long chunk.
    ages=torch.flip(torch.flip(mask,(-1,)).long().cumsum(-1),(-1,))
    return mask & (ages<=k)


class Loft(Refrain):
    def read(self,v,panel,code,active):
        return super().read(v,panel,code,latest(active,self.limit))


def equip(net,mode):
    """Use the same fitted tensors. No submodule can read the labelling data."""
    assert type(net) is Refrain and net.slots==32 and net.cycles==1
    if mode=="native":
        return net
    assert mode in ("masked","full")
    new=Loft.__new__(Loft)
    nn.Module.__init__(new)
    # Shallow copy is intentional. The experiment needs bit-identical buffers.
    new.__dict__.update(net.__dict__)
    new.slots,new.limit=CAPACITIES[mode]
    assert all(a is b for a,b in zip(net.parameters(),new.parameters(),strict=True))
    assert not new.training
    return new

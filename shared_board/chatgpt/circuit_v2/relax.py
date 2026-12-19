"""One calibrated inhibitory current from held keys back into Shift."""
import torch
from torch import nn
import contract as io
from salute import Salute


def coupling(inputs):
    # The keyboard supplies two real body contacts. No character or
    # information about what the circuit intends to type is needed.
    return inputs[...,192]*inputs[...,193]/16.


def release(raw,inputs,gain):
    j=io.K+1
    shift=raw[...,j]-gain*coupling(inputs)
    return torch.cat((raw[...,:j],shift[...,None],raw[...,j+1:]),-1)


class Relaxation:
    def __init__(self,seed):
        super().__init__(seed)
        self.release_gain=nn.Parameter(torch.zeros(()),requires_grad=False)

    def key_logits(self,v,t):
        return release(super().key_logits(v,t),t,self.release_gain)


class Relax(Relaxation,Salute):
    """Same V1.1 cascade, motor outputs and current state as GREET."""

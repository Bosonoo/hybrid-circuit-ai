"""Calibrate just the transient touch reference of a continuous hand."""
import torch
from torch import nn

from arrive import offset
from duet import D,clock
from house import LENGTH
from seam import Dock,reference


def adjustment(basis,weights):
    return (basis[:,:,None]*weights.reshape(-1,LENGTH,2)).sum(1)


class Entry:
    def __init__(self,seed):
        super().__init__(seed)
        self.entry=nn.Linear(8,2*LENGTH,bias=False)
        nn.init.zeros_(self.entry.weight)
        self.entry.requires_grad_(False)

    def arrival_error(self,live):
        at=live.slow.flatten(1)[:,D+5:D+6]
        base=offset(self,live)
        delta=adjustment(clock(at,self.spectrum),self.entry(live.arm.features))
        # The resume offset is already relative to a physical interruption.
        # Its origin has no relation to a stroke's nominal first contact.
        return reference(base+delta,live.stitch,live.pause.resumed)


class Land(Entry,Dock):
    """The only added parameters calibrate proximity for rising pressure."""

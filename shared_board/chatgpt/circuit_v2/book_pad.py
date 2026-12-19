"""Optical contacts on the conversational circuit. No destination input."""
import torch
from torch import nn
from book_cell import Rail

TAB,ENTER,ESC=4,5,6


def feedback(codes):
    # Training-only unpacking of two binary differences and a validity lamp.
    # Test instruments read these three quantities directly from the pixels.
    present=(codes>0).float()
    return torch.stack((present,(((codes-1)&1)*2-1)*present,
                        ((((codes-1)>>1)&1)*2-1)*present),-1)


class Pad(Rail):
    def __init__(self,size="small",fast=True):
        super().__init__(size,fast)
        self.lamps=nn.Linear(3,self.d,bias=False)
        nn.init.zeros_(self.lamps.weight)

    def project(self,values):
        return self.lamps(values)*5.

    def practice(self,row,previous):
        current=self.project(feedback((row>>12)&7))
        return self((row&4095).long(),previous,current=current)


def transplant(net,prior):
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    if missing!=["lamps.weight"] or extra or net.lamps.weight.detach().count_nonzero():
        raise ValueError("non-neutral lamp contacts")

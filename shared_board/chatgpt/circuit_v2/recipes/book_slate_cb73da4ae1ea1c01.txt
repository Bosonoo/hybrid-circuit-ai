"""SLATE. Recent owner and observed page contacts in one coincident read.

SILT reads every present trace at the same strength. REED restricts the
additional trace writes to incoming speech. The three groups of slower
links, lamp projections and reply-time bank are identical in every arm.
"""
import torch
from torch import nn

from book_cell import Rail
from book_glint import Glint
from book_scrap import Scrap,sources


class Slate(Glint):
    project=Scrap.project
    practice=Scrap.practice
    deposit=Scrap.deposit

    def __init__(self,size="small",fast=True,kind="slate"):
        if kind not in ("silt","reed","slate"):
            raise ValueError("page treatment")
        super().__init__(size,fast,selective=kind!="silt")
        self.divide=True
        self.page=kind!="reed"
        self.lamps=nn.Linear(3,self.d,bias=False)
        nn.init.zeros_(self.lamps.weight)
        group=torch.tensor([1.,-1.,1.,-2.]).repeat(self.rows//4)
        self.register_buffer("group",group,persistent=False)

    def eligible(self,tokens,listener):
        side=sources(tokens,listener)
        return ((side>0.)|((side==-2.)&self.page))&(tokens>=8)


def transplant(net,prior):
    if type(prior) is not Rail or type(net) is not Slate or net.d!=prior.d:
        raise ValueError("wrong parent")
    missing,extra=net.load_state_dict(prior.state_dict(),strict=False)
    expected={"contacts.weight","address.weight","rate.weight","slow","couple.weight",
              "access.weight","imprint.weight","returning.weight","fan.weight",
              "probe.weight","intensity.weight","spread.weight","lamps.weight"}
    if extra or set(missing)!=expected:
        raise ValueError("unexpected inherited keys")
    for layer in (net.couple,net.returning,net.spread,net.intensity,net.lamps):
        if layer.weight.count_nonzero().item():
            raise ValueError("non-neutral port")

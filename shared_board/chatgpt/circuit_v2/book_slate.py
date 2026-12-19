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
from book_scan import scan


class Slate(Glint):
    project=Scrap.project
    practice=Scrap.practice
    deposit=Scrap.deposit

    def __init__(self,size="small",fast=True,kind="slate"):
        if kind not in ("silt","reed","slate","quartz"):
            raise ValueError("page treatment")
        super().__init__(size,fast,selective=kind!="silt")
        self.divide=True
        self.preserve=kind=="quartz"
        self.page=kind!="reed"
        self.lamps=nn.Linear(3,self.d,bias=False)
        nn.init.zeros_(self.lamps.weight)
        group=torch.tensor([1.,-1.,1.,-2.]).repeat(self.rows//4)
        self.register_buffer("group",group,persistent=False)

    def response(self,tokens,voltage,last):
        if not self.preserve:
            return super().response(tokens,voltage,last)
        # The page contact is observed light. Word-piece age advances
        # only for a piece of the circuit's own reply, never on a key.
        plan,age,speaker=last
        side=sources(tokens,-speaker)
        begin=tokens==2
        keep=(side<0.)&~begin
        advance=(side==-1.)&(tokens>=8)
        hold=keep[:,:,None].float().expand(-1,-1,self.plans)
        pulse=torch.tanh(self.imprint(voltage).float())*begin[:,:,None]
        carry=scan(hold,pulse,plan,self.fast)
        # Multiplication by one and injection of zero preserves every
        # one of the 32 clocks across a navigation or document contact.
        dt=advance[:,:,None]
        retention=torch.where(dt,self.retention,keep[:,:,None].float())
        since=scan(retention,dt*(1.-self.retention),age,self.fast)
        gates=torch.sigmoid(self.access(voltage).float())
        values=torch.cat((carry,since),-1)
        extra=self.returning(values*gates).float()
        last_side=(-side[:,-1:]).clamp_min(0.).contiguous()
        return extra,(carry[:,-1].contiguous(),since[:,-1].contiguous(),last_side)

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

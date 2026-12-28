"""BRASSKEY. One directed interaction between two existing owner-message currents."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballotbox_cell import torch,views,threader_cell
from sparekey_cell import step as contact

MODES=("native","full","half","linked","reverse")


def amount(hold,mode):
    if mode=="native":return 0.*hold
    if mode=="full":return torch.ones_like(hold)
    if mode=="half":return torch.full_like(hold,.5)
    if mode=="linked":return hold
    assert mode=="reverse"
    return 1.-hold


class Port:
    def __init__(self,receiver,drive):
        self.receiver=receiver
        self.line=receiver.line
        self.drive=drive

    def __call__(self,x,valid):
        features,sites=views(self.receiver.layer,x,valid)
        _,_,delta=self.receiver.vote(*features,flat=self.receiver.flat)
        assert self.drive.shape==(len(x),1)
        return features[-1]+self.drive*delta,sites

    current=threader_cell.Gate.current


class Same:
    """Reuse a single switch computation on this edge. Nothing remains after the step."""
    def __init__(self,gate,seen):
        self.seen=seen
        self.one=gate(seen,"both")
        self.levels=gate.levels
        self.pressure=gate.levels(self.one[0])[1]

    def __call__(self,x,mode):
        assert x is self.seen and mode=="both"
        return self.one


def step(floor,receiver,gate,bank,seen,prior,mode):
    joint=Same(gate,seen)
    port=Port(receiver,amount(joint.pressure,mode))
    return contact(floor,port,joint,bank,seen,prior,"conflict")[0]

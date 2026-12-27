"""One extra inlet into the existing twelfth voltage layer. No task or class IDs."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cell as base
from brocade_cell import torch,nn,F,contact,Relay,m,WIDTH

ARMS=("focus","field")
MODES=("normal","sham","cut","pulse","switch")
EXTRA=51200
SCALE=.75


class Drive(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Linear(WIDTH*m.BITS,64,bias=False)
        self.send=nn.Linear(64,640,bias=False)
        nn.init.zeros_(self.send.weight)
        assert sum(p.numel() for p in self.parameters())==EXTRA

    def forward(self,sig,seen,arm):
        assert arm in ARMS
        if arm=="focus":source=sig[:,:WIDTH]
        else:
            valid=seen[2].unsqueeze(-1)
            current=seen[1][:,:,m.ADDR:] * valid
            source=(current.sum(1)/valid.sum(1).clamp_min(1)).reshape(len(sig),m.COUNT,m.BITS)
            source=F.normalize(source[:,:WIDTH],dim=-1,eps=.05)
        assert source.shape==(len(sig),WIDTH,m.BITS)
        middle=self.entry(source.flatten(1)*math.sqrt(m.BITS)).tanh()
        return self.send(middle).tanh()


def emit(tokens,contacts):
    # 0 reset, 1 incoming, 2 writer, 3 stop. Practice histories have
    # exactly one initial reset. No length or target labels are consulted.
    begin=tokens.eq(2).long().cumsum(1)
    inbound=tokens.eq(1).long().cumsum(1)
    live=(begin>0)&(begin==inbound)&(tokens.eq(2)|tokens.ge(8))
    v=contacts.gather(1,(begin-1).clamp_min(0).unsqueeze(-1).expand(-1,-1,640))
    return v*live.unsqueeze(-1),live,begin


def voltage(core,tokens,drive,previous=None):
    # The local hook adds to precisely one layer, before its normalisation,
    # recurrence and nonlinearity. It never changes a receipt or a parameter.
    assert drive.shape==(*tokens.shape,640)
    def add(layer,args):
        v,mem,reset=args
        scale=(v.square().mean(-1,keepdim=True)+1.e-5).sqrt()
        return v+SCALE*scale*drive,mem,reset
    handle=core.base.layers[-1].register_forward_pre_hook(add)
    try:return base.voltage(core,tokens,previous)
    finally:handle.remove()

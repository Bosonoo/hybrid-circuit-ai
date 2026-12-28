"""SERIF. Reuse the compressed displacement with a scalar gate from the preceding relay."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midword_cell import torch,old,nn,F,Shift as Original,N
ARMS=("spell","other")
EXTRA=dict.fromkeys(ARMS,7336)


class Shift(Original):
    def __init__(self,start,linked,arm):
        assert arm in ARMS
        super().__init__(start,linked,"thin")
        self.arm=arm

    def gate(self,live,trace):
        mass=trace.sum(-1,keepdim=True).clamp(0.,1.)
        return live*(mass if self.arm=="spell"else 1.-mass)


def advance(net,v,raw,last,signals,mode,trace,cut=False):
    base=net.relay
    live=last.ne(2).float()[:,None]
    echo=(signals*base.book[last][:,None]).sum(-1)/math.sqrt(old.b.m.BITS)
    end=(signals*base.book[3]).sum(-1)/math.sqrt(old.b.m.BITS)
    kind=(mode/4.).tanh()
    x=torch.cat((v.float(),kind,echo*3.,end*3.),-1)
    gate=net.adjustment.gate(live,trace)
    scores=net.adjustment(base,x,gate,cut)
    z=torch.cat((scores,echo,end,kind,live),1)
    choice,current,_=net.treadle(z,trace)
    return old.project(base,choice,raw,signals),choice,current

"""RUSHES • carry the current assignment through a change of subject.

There is one forward transition. The only input is an observed piece and
the previous electrical state. All output-conditioned activity in the linked
writer uses the piece actually fed to the transition.
"""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_cell as base

D=128
SALT=9148753
ARMS=("carry","now","gru")
ALL=("linked",)+ARMS


class Hold(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ALL
        self.arm=arm
        if arm=="gru":self.cell=nn.GRUCell(D,D)
        else:self.charge=nn.Linear(2*D,3*D)
        self.apply_current=nn.Linear(D,D+1)
        nn.init.zeros_(self.apply_current.weight)
        nn.init.zeros_(self.apply_current.bias)
        self.count=sum(p.numel()for p in self.parameters())
        assert self.count==(3*D*(2*D+1+(arm=="gru"))+(D+1)**2)

    def advance(self,x,old):
        if self.arm=="gru":return self.cell(x,old)
        if self.arm=="linked":return torch.zeros_like(x)
        past=x if self.arm=="now"else old
        retain,copy,signed=self.charge(torch.cat((x,past),-1)).chunk(3,-1)
        blend=copy.sigmoid()
        candidate=blend*x+(1.-blend)*signed.tanh()
        keep=retain.sigmoid()
        return keep*past+(1.-keep)*candidate

    def adjustments(self,h):
        y=self.apply_current(h).tanh()
        return 2.*y[:,:D],8.*y[:,D:]


def create(i,arm):
    assert i in (1,2,3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SALT+i)
        return Hold(arm)


def sense(writer,state):
    return torch.cat((base.reduce(state[-1][-1]),writer.evidence(state)),1)


class Writer(nn.Module):
    def __init__(self,writer,hold):
        super().__init__()
        self.parent=writer
        self.hold=hold

    def initial(self,n):
        previous=self.parent.initial(n)
        return ((previous[0][0].new_zeros(n,D),),)+previous

    @property
    def intent(self):return self.parent.intent

    def forward(self,tokens,past):
        assert tokens.shape==(len(past[0][0]),1)
        raw,continued=self.parent.stage(tokens,past[1:])
        onset=tokens.eq(2)
        sample=sense(self.parent,continued)
        before=past[0][0].masked_fill(tokens.eq(0),0.)
        after=torch.where(onset,self.hold.advance(sample,before),before)
        adjust,silence=self.hold.adjustments(after)
        logits=self.parent.interaction.apply_to(raw,onset[:,0],sample+adjust)
        # Piece 3 closes any ordinary response. In training it is column 0
        # of the compact loss table. This reversible modulation is onset-only.
        logits[:,3:4]=logits[:,3:4]+silence*onset
        return logits[:,None],((after,),)+continued

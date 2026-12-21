"""STEWARD. One learned permission at each row of a running word circuit."""
import torch
from torch import nn
from wholeword_cell import Region,INNER,ROWS,VALUE

WIDTH=12
BOUND=4.


class Permission(Region):
    def __init__(self,mode):
        super().__init__("local")
        assert mode in ("blind","row","rotate")
        self.mode=mode
        self.signal=nn.Linear(2*INNER,WIDTH)
        self.keys=nn.Parameter(torch.randn(ROWS,WIDTH)*.1)
        self.offer=nn.Linear(VALUE,WIDTH,bias=False)
        self.compare=nn.Linear(VALUE,WIDTH,bias=False)
        self.influence=nn.Linear(WIDTH,1,bias=False)
        nn.init.zeros_(self.influence.weight)

    def permission(self,field,change,bank):
        if self.mode=="row":
            content=bank
        elif self.mode=="rotate":
            content=torch.roll(bank,1,dims=1)
        else:
            # Use the same projections on the current utterance. No old row,
            # pooled bank, lookup result or target can enter this control.
            content=torch.roll(change,1,dims=1)
        drive=self.keys+self.signal(field)[:,None]+self.offer(change)+self.compare(content)
        term=self.influence(drive.tanh()).squeeze(-1)
        return BOUND*(term/BOUND).tanh()

    def integrate(self,field,keep,change,bank):
        # If baseline carry is h and write fraction is p=1-h, the new
        # denominator is h+exp(delta)*p. The content competition is fixed.
        ratio=self.permission(field,change,bank).exp()
        divisor=keep+(1.-keep)*ratio
        hold=keep/divisor
        delta=change*(ratio/divisor).unsqueeze(-1)
        return super().integrate(field,hold,delta,bank)

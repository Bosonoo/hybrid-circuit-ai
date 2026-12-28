"""BUCKLE. One auxiliary pair of causal currents per interaction channel."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_cell as base
from twinlamp_cell import H,D,torch,nn,scan

MODES=("sum","now","bind")
ARMS=tuple(a+"_"+m for a in ("deal","weave") for m in MODES)
WIDTH=4
PARAMS=(D+1)*2*WIDTH+(WIDTH+1)*2


def trace(x,h,start,live,clear):
    """Exact affine recurrence in reals. Zero or one new piece at each beat."""
    term=x*live.unsqueeze(2)
    if clear is not None:
        hold=torch.where(live,h,1.).masked_fill(clear,0.)
        return scan(hold.unsqueeze(-1).expand_as(term).contiguous(),term.contiguous(),start,False)
    # No reset in these padded chunks. Cumulative product is strictly positive.
    powers=torch.where(live,h,1.).cumprod(1).unsqueeze(-1)
    return powers*(start.unsqueeze(1)+(term/powers).cumsum(1))


class Pulse(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in MODES
        self.kind=kind
        self.first=nn.Linear(D,WIDTH*2)
        self.last=nn.Linear(WIDTH,2)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        assert sum(p.numel()for p in self.parameters())==PARAMS==1042

    def initial(self,n):
        return self.first.weight.new_zeros(n,2*WIDTH)

    def forward(self,x,live,previous=None,clear=None):
        if previous is None:previous=self.initial(len(x))
        assert x.size(1)<=128 and x.shape[:2]==live.shape
        u,v=previous.chunk(2,1)
        a,b=self.first(x).tanh().chunk(2,-1)
        fast=trace(.35*a,.65,u,live,clear)
        prev=torch.cat((u.unsqueeze(1),fast[:,:-1]),1)
        if clear is not None:prev=prev.masked_fill(clear.unsqueeze(2),0.)
        if self.kind=="bind":p=prev*b
        elif self.kind=="now":p=a*b
        else:p=.5*(prev+b)
        slow=trace(p,.96,v,live,clear)
        return self.last(slow),torch.cat((fast,slow),-1)


class Current(nn.Module):
    """Keeps Full's existing transition and inserts only the extra read term."""
    def __init__(self,cell,add):
        super().__init__()
        self.cell,self.add=cell,add

    def initial(self,n):
        z,s=self.cell.initial(n)
        return torch.cat((z,self.add.initial(n)),1),s

    def controls(self,x,heard,clear,previous,mode,fast=False):
        assert mode=="split" and not fast
        z,g,r,_=self.cell.controls(x,heard,clear,previous[:,:H],mode,False)
        correction,extra=self.add(x,heard,previous[:,H:],clear)
        d=(self.cell.read(z)+correction).sigmoid()
        return torch.cat((z,extra),2),g,r,d

    forward=base.Filter.forward

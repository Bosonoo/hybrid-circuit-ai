"""A six-current hold from a question to the next line, inside the circuit."""
import torch
from torch import nn
from torch.nn import functional as F
import accord
import defer_after as da
import defer_cell as d
import thread_memory as t
import trail_memory as z


WIDTH=da.BASE+da.MORE
WINDOW=5*z.WIRES
RIDGE=1.e-6


def amplitude(x):
    return ((x-.6)*5.).clamp(0.,1.)


class Initiation(nn.Module):
    """The row can supply its first predicted output only when occupied."""
    def __init__(self):
        super().__init__()
        self.ask=nn.Linear(z.FEATURES,t.ROWS)
        self.start=nn.Linear(WINDOW,1)
        self.next=nn.Parameter(torch.zeros(t.ROWS,t.VOCAB))
        self.grounded=True

    def forward(self,held,tail,bank,active):
        voltage,row=held.max(1)
        opening=self.start(tail)[:,0]
        mass=bank[:,:,0].sum(-1).gather(1,row[:,None])[:,0]
        supported=mass if self.grounded else torch.ones_like(mass)
        level=amplitude(torch.minimum(torch.minimum(voltage,opening),supported))
        return self.next[row],level[:,None]*active[:,None]


class PrefaceCore(da.AfterCore):
    consume=False

    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.launch=Initiation()

    def initial(self,n):
        st=super().initial(n)
        return st._replace(lkey=F.pad(st.lkey,(0,t.ROWS)))

    def contact(self,key,now,valid):
        prev,held=key[:,:WIDTH],key[:,WIDTH:]
        extra,drive,power=super().contact(prev,now,valid)
        # The end-of-line symbol is unique to this text protocol. Invalid
        # symbols retain the intent. No exam mask determines when to fire.
        evidence=self.launch.ask(prev[:,z.CUT:d.BASE]).clamp(0.,1.)
        after=torch.lerp(held,evidence,now[:,:1]*valid[:,None])
        slot=z.CUT-t.PREVIOUS
        lead,opening=self.launch(after,extra[:,slot:slot+WINDOW],d.memory(prev),valid)
        voltage=(1.-opening)*power+opening
        combined=((1.-opening)*power*drive+opening*lead)/voltage.clamp_min(1.e-6)
        merged=torch.where(opening>0.,combined,drive)
        if self.consume:
            after=torch.where(opening>0.,0.,after)
        return torch.cat((extra,after),1),merged,voltage


class Preface(accord.Accord):
    core_type=PrefaceCore


class Spent(PrefaceCore):
    consume=True


class Once(Preface):
    core_type=Spent

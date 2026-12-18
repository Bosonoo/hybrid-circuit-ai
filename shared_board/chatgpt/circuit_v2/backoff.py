"""Learn whether another ordinary key attempt might help.

The only new state is a saturating electrical trace. A discrepancy
charges it once, a confirmed character or a changed contact clears it.
No success target from training appears in the running circuit.
"""
from collections import namedtuple
import torch
from torch import nn
from contact_time import Timed
from page import header
from pane_field import HEIGHT,WIDTH
from reflect import Reflect
from scribe import banner,found


Cautious=namedtuple("Cautious",Timed._fields+("mismatch",))


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.fit=nn.Linear(2,1)
        nn.init.zeros_(self.fit.weight)
        nn.init.zeros_(self.fit.bias)

    def forward(self,x):
        return self.fit(torch.cat((x,x.pow(3)),dim=-1))


def voltage(before,current,visible):
    step=(current[:,1:2]>before[:,1:2])&visible
    pulse=(current[:,2:3]>.5)&(before[:,2:3]<.5)&visible
    return step,pulse,((before[:,2:3]>.5)|(current[:,2:3]>.5))&visible


def polarization(s,pulse,advance):
    return torch.where(advance,0.,s+.5*pulse*(1.-s))


def charge(before,after,write,copy):
    # Dialogue position is channel 1. Copy position is channel 0.
    a,b,d=voltage(before.mirror,after.mirror,write)
    cs=after.scribe
    copy_debt=(cs[:,2:3]>.5)&copy
    c=(cs[:,:1]>before.scribe[:,:1])&copy
    e=copy_debt&(before.scribe[:,2:3]<.5)
    f=((before.scribe[:,2:3]>.5)&copy)|copy_debt
    lesson=(before.recent!=after.recent).flatten(1).any(1,keepdim=True)
    lesson|=(before.extra_ink!=after.extra_ink).flatten(1).any(1,keepdim=True)
    return polarization(before.mismatch,b|e,a|c|lesson),d|f


class Backoff(Reflect):
    def __init__(self,seed):
        super().__init__(seed)
        self.recovery=Recovery()

    def initial(self,n):
        x=super().initial(n)
        return Cautious(*x,x.held.new_zeros(n,1))

    def dimensions(self,s):
        d=super().dimensions(s)
        d["state"]["mismatch"]=1
        return d

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        out,live,packet=super().tick(obs,st,text,valid,cut)
        printing=found(banner(obs.pixels[:,0]),self.source_mark)
        talking=header(obs.pixels)[:,None]
        p,busy=charge(st,live,talking,printing)
        expected=self.recovery(p)
        # Permit a pending erase to complete. The existing actuator
        # still decides every key, modifier, movement and release.
        hold=(talking|printing)&~busy&(expected<0.)
        fixed=out._replace(keys=out.keys*(~hold),modifiers=out.modifiers*(~hold))
        return out if cut else fixed,Cautious(*live,p),packet

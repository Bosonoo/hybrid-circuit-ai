"""Training with both start orders. Temporal readouts remain linear."""
import torch
from torch.nn import functional as F
import chime as c


ARMS=("charge","nominal","compensated","scaled")+c.TRAINED


class Bank(c.Bank):
    def channels(self,x,previous=None):
        if self.arm in c.TRAINED:
            return super().channels(x,previous)
        assert self.arm in ARMS
        dt=x[:,:,:1]+1.
        duration=torch.ones_like(dt) if self.arm=="nominal" else dt
        z=torch.exp(-.02*duration*self.rate)
        full=F.linear(x,self.projection).repeat(1,1,3)*c.CHARGE
        arrival=full
        if self.arm in ("scaled","compensated"):
            amount=1.-torch.exp(-.02*self.rate) if self.arm=="compensated" else 1.-z
            arrival=amount*full.tanh()
        h=self.initial(x) if previous is None else previous
        rows=[]
        for keep,current in zip(z.unbind(1),(arrival*.25).unbind(1),strict=True):
            h=(keep*h+current).clamp(-1.,1.)
            rows.append(h)
        return torch.stack(rows,1),h

    def signals(self,x,h=None):
        voltages,last=self.channels(x,h)
        proposals={self.arm:F.linear(voltages.double(),self.readout[:-1].T,self.readout[-1])}
        if self.arm in c.TRAINED:
            proposals[self.arm.replace("learn_","native_")]=self.trained.read(voltages)
        return proposals,last

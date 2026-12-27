"""GUESTPASS. Soft feedback into a single existing stop contact.
Uses the incoming electrical activity and memory before the write.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestword_cell as floor
from guestword_cell import torch,F,ADDR,resonance
from torch import nn
UNITS=12
CHANNELS=20
SIZE=2*UNITS*(CHANNELS+UNITS+1)+UNITS+1
GAIN=56.


def features(addr,valid,memory,past,marks,evidence):
    p,y,gain=marks
    w=evidence["focus"]
    extra=past[:,:ADDR]
    addresses=torch.cat((extra[:,None],addr),1)
    power=resonance(addresses,memory).masked_fill(~F.pad(valid,(1,0),value=True),0.)
    current=power.clone()
    current[:,0]=0.
    top=w.topk(2,dim=1).values
    # Retain the pre-write strengths. No teacher selects the winning contact.
    v=torch.stack((y[:,0],w[:,0],gain[:,0],(w*power).sum(1),(y*power).sum(1),
                   (w*current).sum(1),current.max(1).values,power[:,0],top[:,0],top[:,1],
                   y.square().sum(1)),1)
    signals=torch.cat((p,v,evidence["power"]),1)
    assert signals.size(1)==CHANNELS
    return signals.clamp(0.,2.)


def fixed(x,old):
    # Same .55 centre as VOUCH. A graded transition at a change of subject.
    # Reuse the inhibition while the learned reader favours the old subject.
    active=x[:,2:5].sum(1,True)
    inherited=x[:,5:6]
    proposal=((.55-x[:,8:9])*16.).sigmoid()
    value=inherited*old[:,:1]+(1.-inherited)*proposal
    next_state=old+(active*(value-old[:,:1])).expand_as(old)
    return active*value,next_state


class GuardCurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(CHANNELS,UNITS*2)
        self.returned=nn.Linear(UNITS,UNITS*2,bias=False)
        self.read=nn.Linear(UNITS,1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        assert sum(p.numel()for p in self.parameters())==SIZE

    def forward(self,x,prior,arm):
        assert arm in ("carry","cut","now","off","fixed")
        old=prior if arm=="carry"else prior*0.
        coeff,drive=(self.input(x)+self.returned(old)).chunk(2,dim=1)
        next_state=old+(drive.tanh()-old)*coeff.sigmoid()
        logit=self.read(next_state)
        signal=(logit/3.).tanh().clamp_min(0.)
        if arm=="fixed":signal,next_state=fixed(x,prior)
        if arm=="off":signal=signal*0.
        return signal,next_state,logit


def inject(proposals,signal):
    assert proposals.ndim==2 and proposals.size(1)==17 and signal.shape==(len(proposals),1)
    return proposals+GAIN*F.pad(signal,(1,15))


def empty(x):
    return x.new_zeros(len(x),UNITS)


def scan(module,x,arm,start=None):
    state=empty(x[0])if start is None else start
    records=[]
    for row in x:
        power,state,energy=module(row,state,arm)
        records.append((power,state,energy))
    return tuple(torch.stack(q)for q in zip(*records,strict=True))

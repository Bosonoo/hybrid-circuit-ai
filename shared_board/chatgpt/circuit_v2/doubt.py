"""Learning when to cue a refusal in a single TETHER transition.

No question labels, text comparison, answers or host lookups at inference.
The six learned requests and the six other-attribute contacts use the same
four-symbol receptive fields on the existing continuous delay line.
"""
import torch
from torch import nn
from torch.nn import functional as F
import tether as t
import preface as p

K=t.K
W=4
H=32
CLASSES=2*K+1
DIM=(p.z.WIRES*W+1)*H+(H+1)*CLASSES+p.t.VOCAB


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(p.z.WIRES*W,H)
        self.topic=nn.Linear(H,CLASSES)
        self.first=nn.Parameter(torch.zeros(p.t.VOCAB),requires_grad=False)

    def logits(self,trace):
        x=trace.unfold(1,p.z.WIRES*W,p.z.WIRES)
        y=F.relu(self.local(x)).amax(1)
        return self.topic(y)

    def forward(self,trace,rows,reverse=False):
        mass=rows[:,:,0].sum(2).clamp(0.,1.)
        if reverse:
            mass=1.-mass
        score=self.logits(trace).softmax(1)
        risk=score[:,K:2*K].sum(1)+(score[:,:K]*(1.-mass)).sum(1)
        return ((risk[:,None]-.8)/.15).clamp(0.,1.)


def combine(held,signal,first,opener,now,valid,extra,drive,force):
    live=valid[:,None]
    rest=torch.lerp(held,signal,now[:,:1]*live)
    pulse=rest*p.amplitude(opener)*live
    strength=(1.-pulse)*force+pulse
    mix=((1.-pulse)*force*drive+pulse*first)/strength.clamp_min(1.e-6)
    # A veto consumes the whole start excitation, including its polarity.
    tail=torch.where(pulse>0.,0.,extra[:,-K:])
    remaining=torch.where(pulse>0.,0.,rest)
    return (torch.cat((extra[:,:-K],tail,remaining),1),
            torch.where(pulse>0.,mix,drive),strength)


class DoubtCore(t.TetherCore):
    reverse=False  # Used only in a separate causal comparison.

    def __init__(self,seed,mode):
        super().__init__(seed,mode)
        self.evidence=Evidence()

    def initial(self,n):
        state=super().initial(n)
        return state._replace(lkey=F.pad(state.lkey,(0,1)))

    def contact(self,key,now,valid):
        prev=key[:,:-1]
        extra,drive,force=super().contact(prev,now,valid)
        slot=p.z.CUT-p.t.PREVIOUS
        score=self.evidence(prev[:,p.z.CUT:p.d.BASE],p.d.memory(prev),self.reverse)
        opening=self.launch.start(extra[:,slot:slot+p.WINDOW])
        return combine(key[:,-1:],score,self.evidence.first,opening,now,valid,
                       extra,drive,force)


class Doubt(t.Tether):
    core_type=DoubtCore

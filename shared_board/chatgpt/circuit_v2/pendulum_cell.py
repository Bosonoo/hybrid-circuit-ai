"""Bounded two-voltage word sweeps for the same four decisions in FAIRLEAD."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_cell as prior
from fairlead_cell import torch,nn,F,FEATURE,H

TRAIN=("plain","positive","signed","clock","turn")
SIZES={k:prior.PARAMS+(k!="plain")*(H+1)*H//2 for k in TRAIN}
assert H==48 and SIZES["plain"]==7047 and SIZES["turn"]==8223


def rates(mode,q,b,interval,cut=False):
    """Each q controls one pair. dt multiplies frequency only.

    Rational addition forms give exactly .75 at zero. No division by a
    cumulative product, including when a current is completely erased.
    """
    if mode=="signed":
        t=(q*(3./7.)+b*(3./7.)).tanh()
        r=(.75+t)/(1.+.75*t)
    else:
        t=(.5*(q+b)).tanh()
        r=(.75*(1.+t))/(1.+.5*t)
    angle=torch.zeros_like(q)
    if mode in ("clock","turn"):
        angle=math.pi*b.tanh()*interval
        if mode=="turn"and not cut:angle=angle+math.pi*q.tanh()
    return r,angle


def rotate(x,t):
    a,b=x.unbind(-1)
    c,s=t.cos(),t.sin()
    return torch.stack((a*c-b*s,b*c+a*s),-1)


def serial(v,r,t):
    """Reference in real arithmetic. Emit the input state at each contact."""
    state=torch.zeros_like(v[:,0])
    parts=[]
    for x,k,a in zip(v.unbind(1),r.unbind(1),t.unbind(1),strict=True):
        parts.append(state)
        state=k[...,None]*rotate(state,a)+(1.-k.abs())[...,None]*x
    return torch.stack(parts,1),state


def parallel(v,r,t):
    """Apply the same real 2x2 rotations with a complex view of paired values."""
    a=torch.complex(r*t.cos(),r*t.sin())
    x=torch.view_as_complex(v.contiguous())*(1.-r.abs())
    step=1
    while step<v.size(1):
        later=a[:,step:]
        x=torch.cat((x[:,:step],x[:,step:]+later*x[:,:-step]),1)
        a=torch.cat((a[:,:step],later*a[:,:-step]),1)
        step*=2
    y=torch.view_as_real(x)
    return torch.cat((torch.zeros_like(y[:,:1]),y[:,:-1]),1),y[:,-1]


def sweep(mode,z,valid,gate,interval=None,cut=False,reference=False):
    """Current message only. The two sweeps still meet at each real word."""
    n,t,d=z.shape
    assert d==H and valid.shape==(n,t)
    if interval is None:interval=z.new_ones(n,t)
    assert interval.shape==(n,t) and interval.dtype==z.dtype
    q=F.linear(z,gate.weight)
    r,angle=rates(mode,q,gate.bias,interval[...,None],cut)
    r=torch.where(valid[...,None],r,1.)
    angle=torch.where(valid[...,None],angle,0.)
    # Put the right-to-left sweep in the other half of the batch.
    def both(s):
        l,h=s.chunk(2,2)
        return torch.cat((l,h.flip(1)),0)
    x=both(z).reshape(2*n,t,H//4,2)
    previous,final=(serial if reference else parallel)(x,both(r),both(angle))
    left,right=previous.flatten(2).chunk(2,0)
    return torch.cat((left,right.flip(1)),2),final


class Turning(prior.Decide):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        assert mode in TRAIN[1:]
        self.gate=nn.Linear(H,H//2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        assert sum(p.numel()for p in self.parameters())==SIZES[mode]

    def forward(self,obs,cut=False,interval=None,drop_phase=False,reference=False):
        x,_,valid=obs
        live=valid.unsqueeze(-1)
        z=self.local(x).tanh()*live
        h,_=sweep(self.mode,z,valid,self.gate,interval,drop_phase,reference)
        current=z+(0. if cut else 2.)*h*z.roll(H//2,2)
        average=current.sum(1)/valid.sum(1,True)
        peak=current.masked_fill(~live,-1.e4).amax(1)
        policy=self.intent(torch.cat((peak,average),1)).log_softmax(-1)
        rank=self.select(current).squeeze(-1).masked_fill(~valid,-1.e4)
        relation=(rank.softmax(1)[:,None]@self.kind(x[:,:,:FEATURE])).squeeze(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(current).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)


def extend(model,mode):
    import copy
    assert mode in TRAIN
    if mode=="plain":return copy.deepcopy(model)
    with torch.random.fork_rng(devices=[]):
        m=Turning(mode).to(model.local.weight)
    missing,extra=m.load_state_dict(model.state_dict(),strict=False)
    assert set(missing)=={"gate.weight","gate.bias"} and not extra
    return m.train(model.training)

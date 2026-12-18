"""Simultaneous impulse and interval experiment. No external timer, counter or actions."""
import math
import torch
from torch import nn
from torch.nn import functional as F


WIDTH=24
RATE=(.01,.1,.4)
CHARGE=.01
RIDGE=1.e-8
FIXED=("charge","nominal","diagonal","scaled","compensated","single")
TRAINED=("learn_rc","learn_gru","learn_scaled")
ARMS=FIXED+TRAINED


def optics(seed):
    g=torch.Generator().manual_seed(21041041+seed)
    return torch.linalg.qr(torch.randn(8,8,dtype=torch.float64,generator=g)).Q.float()


class Bank(nn.Module):
    """Each row sees the same mixed current on several discharge timescales.

    A diagonal GRU here means a constant update bias and no pressure from
    the previous hidden state on its candidate. The trained controls retain
    their full recurrence. Only the fixed arms use this orthogonal basis.
    """
    def __init__(self,arm,seed,learned=None):
        super().__init__()
        assert arm in ARMS and seed in (1,2,3)
        self.arm=arm
        if arm in TRAINED:
            assert learned is not None and learned.arm==arm.removeprefix("learn_")
            self.trained=learned
        else:
            assert learned is None
            rate=RATE if arm!="single" else (RATE[1],)*3
            self.register_buffer("rate",torch.tensor(rate).repeat_interleave(8))
            self.register_buffer("projection",optics(seed))
        self.register_buffer("readout",torch.zeros(WIDTH+1,6,dtype=torch.float64))

    def initial(self,x):
        return x.new_zeros(len(x),WIDTH)

    def channels(self,x,previous=None):
        # Projection is independent per exposure. Hidden changes remain
        # strictly causal even when all input projections are batched.
        assert x.ndim==3 and x.size(-1)==8 and x.dtype==torch.float32
        h=self.initial(x) if previous is None else previous
        assert h.shape==(len(x),WIDTH)
        dt=x[:,:,:1]+1.
        result=[]
        if self.arm in TRAINED:
            for phase,step in zip(self.trained.input(x).unbind(1),dt.unbind(1),strict=True):
                h=self.trained.step(phase,h,step)
                result.append(h)
        else:
            full=F.linear(x,self.projection).repeat(1,1,3)*CHARGE
            duration=torch.ones_like(dt) if self.arm in ("nominal","diagonal") else dt
            z=torch.exp(-.02*duration*self.rate)
            if self.arm in ("charge","nominal","single"):
                arrival=full
            else:
                candidate=full.tanh()
                amount=1.-torch.exp(-.02*self.rate) if self.arm=="compensated" else 1.-z
                arrival=amount*candidate
            for keep,delta in zip(z.unbind(1),arrival.unbind(1),strict=True):
                h=(keep*h+delta).clamp(-1.,1.)
                result.append(h)
        return torch.stack(result,1),h

    def forward(self,x,previous=None):
        feature,last=self.channels(x,previous)
        return F.linear(feature.double(),self.readout[:-1].T,self.readout[-1]),last


class Statistics:
    """Accumulate sufficient statistics on valid training targets only."""
    def __init__(self):
        self.gram=torch.zeros(6,WIDTH+1,WIDTH+1,dtype=torch.float64)
        self.value=torch.zeros(6,WIDTH+1,dtype=torch.float64)
        self.saturated=0

    def observe(self,feature,gold,valid):
        assert feature.shape[:2]==gold.shape[:2] and valid.shape==gold.shape
        self.saturated+=int((feature.abs()>=1.).sum())
        x=F.pad(feature.flatten(0,1).double(),(0,1),value=1.)
        y=gold.flatten(0,1).double()
        mask=valid.flatten(0,1)
        self.value+=(y*mask).T@x
        for k in range(6):
            selected=x[mask[:,k]]
            self.gram[k]+=selected.T@selected

    def solve(self):
        sizes=self.gram[:,-1,-1]
        assert sizes.min()>0
        mean=self.gram[:,:-1,-1]/sizes[:,None]
        average=self.value[:,-1]/sizes
        xx=self.gram[:,:-1,:-1]/sizes[:,None,None]-mean[:,:,None]*mean[:,None,:]
        xy=self.value[:,:-1]/sizes[:,None]-mean*average[:,None]
        sd=xx.diagonal(dim1=1,dim2=2).clamp_min(1.e-30).sqrt()
        gram=xx/sd[:,:,None]/sd[:,None,:]
        right=xy/sd
        reg=gram.diagonal(dim1=1,dim2=2).mean(1)*RIDGE
        unit=torch.eye(WIDTH,dtype=gram.dtype)
        scaled=torch.linalg.solve(gram+reg[:,None,None]*unit,right.unsqueeze(-1)).squeeze(-1)
        coeff=scaled/sd
        intercept=average-(coeff*mean).sum(1)
        weights=torch.cat((coeff.T,intercept[None]),dim=0)
        assert weights.isfinite().all()
        return weights

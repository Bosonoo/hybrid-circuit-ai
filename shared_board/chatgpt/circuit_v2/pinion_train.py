"""Local fit on synthetic presses only. No vocabulary or answer labels."""
import torch
from torch.nn import functional as F
import numpy as np

UPDATES=320
BATCH=256
RATE=.025
SIGMA=1.2
SALT=5420903


def volts(v):
    aim=12.*v[0].tanh()
    out=v[1].tanh()
    return torch.stack((aim,6.*out/out.norm().clamp_min(1.)))


def train(seed):
    g=torch.Generator().manual_seed(SALT+seed)
    raw=(torch.randn(2,2,generator=g)*.09).requires_grad_()
    optimizer=torch.optim.Adam([raw],lr=RATE)
    history=[]
    for i in range(1,UPDATES+1):
        pos,action=volts(raw)
        land=pos+SIGMA*torch.randn(BATCH,2,generator=g)
        # A correct ordinary click lands inside. A paired withdrawal must
        # leave before the pressure falls. No desired side or direction.
        normal=land.abs().amax(-1)-9.
        cancel=15.-(land+action).abs().amax(-1)
        value=(F.softplus(normal,beta=2)+F.softplus(cancel,beta=2)).mean()
        assert torch.isfinite(value)
        optimizer.zero_grad()
        value.backward()
        grad=float(raw.grad.norm())
        optimizer.step()
        if i in (1,2,4,8)or i%16==0:
            history.append(dict(step=i,loss=float(value.detach()),norm=grad,
                                after=volts(raw.detach()).tolist()))
    assert history[0]["norm"]>0 and len(history)==24
    pair=volts(raw.detach()).numpy().copy()
    assert np.linalg.norm(pair[1])<=6.000001
    return pair,history

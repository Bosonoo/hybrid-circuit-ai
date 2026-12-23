"""Change sensitivity to exact delay without adding training coefficients."""
from pathlib import Path
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicker_cell as earlier
from wicker_cell import INIT,DELAY,FALL,D,R,count
from wickerr_cases import ARMS


class Window(nn.Sequential):
    def forward(self,v):
        p=v.unflatten(-1,(DELAY+1,D))
        a,b=p[...,0,:],p[...,1:,:]
        features=torch.cat((a,b.amin(-2),b.mean(-2),b.amax(-2)),-1)
        return super().forward(features)


def kind(arm):
    assert arm in ARMS
    return {"window":"links","pooled":"pool"}.get(arm,arm)


def make(i,arm):
    model=earlier.make(i,kind(arm))
    if arm in ("window","pooled"):
        model.take=Window(*list(model.take.children()))
    return model

"""NEARLINER. Shared forward or backward electrical inhibition along a single view."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nearline_cell as prev
from nearline_cell import BASE,field

FIT=("plain","relay","reverse","shape","shuffle")
ARMS=(*BASE,*FIT)


def part(z,mode):
    assert z.shape[-1]==32 and mode in FIT
    return z[...,16:] if mode=="shape" else z


def select(features,keep,head,mode):
    if mode=="plain":
        return prev.select(features,keep,head)
    assert mode in FIT
    # Pass the unclaimed fraction to the next occupied site. Compute in log space.
    v=features @ head
    rest=F.logsigmoid(-v)*keep
    if mode=="reverse":
        spent=F.pad(rest[:,1:].flip(1).cumsum(1).flip(1),(0,1))
    else:
        spent=F.pad(rest[:,:-1].cumsum(1),(1,0))
    level=F.logsigmoid(v)+spent
    return level.masked_fill(keep.eq(0),-1e4).softmax(1)*keep


def project(net,x,mode,head=None):
    assert mode in ARMS
    if mode in BASE:
        return prev.project(net,x,mode,head)
    z,keep=field(net,x)
    return select(part(z,mode),keep,head,mode)


def display(net,x,values,mode,head):
    if mode in BASE:
        return prev.display(net,x,values,mode,head)
    weights=project(net,x,mode,head)
    return torch.bmm(weights[:,None],values).squeeze(1)

"""NEARLINE. A single shared display projection. No words, templates, decisions or target locations."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_cell as body

FIT=("local","shape","joint","shuffle")
BASE=("old","first","three")
ARMS=(*BASE,*FIT)


def field(net,x):
    keep=x[...,-1:]
    y=F.pad(x,(0,0,1,1))
    local=net.local(torch.cat((y[:,:-2],x,y[:,2:]),-1)).tanh()*keep
    shape=torch.cat((x[...,32:],y[:,:-2,32:]),-1)*keep
    return torch.cat((local,shape),-1),keep[:,:,0]


def part(z,mode):
    assert z.shape[-1]==32 and mode in FIT
    if mode=="local":
        return z[...,:16]
    if mode=="shape":
        return z[...,16:]
    return z


def select(features,keep,head):
    return (features @ head).masked_fill(keep.eq(0),-1e4).softmax(1)*keep


def project(net,x,mode,head=None):
    assert mode in ARMS
    if mode in FIT:
        z,mask=field(net,x)
        return select(part(z,mode),mask,head)
    if mode in ("first","three"):
        x=x.clone()
        x[:,1 if mode=="first" else 3:]=0.
    return net.sense(x)[1][:,body.ROWS]


def display(net,x,values,mode,head):
    if mode=="old":
        return net.inspect(x,values)
    w=project(net,x,mode,head)
    return torch.bmm(w[:,None],values).squeeze(1)

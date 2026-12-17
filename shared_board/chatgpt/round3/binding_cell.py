"""R3BIND. Six 32-value fields. One scoring rule and the same training budget."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit

ARMS=("marg","joint","round","corr","row","peaks")


def store_view(p,arm):
    """Only this function sees the spatial heatmap. No query arrives yet."""
    assert arm in ARMS and p.shape[1:]==(16,16)
    # Form fixed projections in double precision then store float32.
    u=torch.arange(16,dtype=torch.double)
    z=p.double()
    a=z.sum(-2)
    b=z.sum(-1)
    if arm=="marg":
        code=torch.cat((a,b),1)
    elif arm=="row":
        # Two numbers per row. Distinct columns on one row can collide.
        code=torch.cat((b,(z @ u)/15.),1)
    elif arm=="peaks":
        # Bounded list with explicit positions, mass, and two idle values.
        mass,index=p.flatten(1).topk(10,1)
        code=F.pad(torch.stack((mass,(index%16)/15.,(index//16)/15.),-1).flatten(1),(0,2))
    else:
        cross=(z*(u[:,None]*u[None,:])).sum((1,2))/225.
        if arm=="round":
            cross=(255*cross).round()/255
        if arm=="corr":
            # Spend the extra lane on normalized centred covariance.
            total=a.sum(-1).clamp_min(1.e-9)
            x=(a @ u)/(15.*total)
            y=(b @ u)/(15.*total)
            varx=(a @ u.square())/(225.*total)-x*x
            vary=(b @ u.square())/(225.*total)-y*y
            cross=(cross/total-x*y)/(varx*vary).clamp_min(1.e-16).sqrt()
            cross=cross.clamp(-1.,1.)
        code=torch.cat((a,b[:,:15],cross[:,None]),1)
    assert code.shape==(len(p),32)
    return code.float()


def available(code,arm):
    """Extract comparable candidates. Candidate identity is never supplied."""
    grid=torch.arange(16,dtype=code.dtype).expand(len(code),16)/15.
    left,right=code.chunk(2,-1)
    joint=code.new_zeros(len(code),1)
    if arm=="peaks":
        w,x,y=F.pad(code[:,:30],(0,18)).view(-1,16,3).unbind(-1)
        mx=(x*w).sum(-1,keepdim=True)
    elif arm=="row":
        w=left
        y=grid
        x=right/left.clamp_min(1.e-7)
        mx=right.sum(-1,keepdim=True)
    else:
        y=grid
        mx=(left*grid).sum(-1,keepdim=True)
        x=mx.expand_as(y)
        if arm=="marg":
            w=right
        else:
            remain=right[:,:15]
            last=left.sum(-1,keepdim=True)-remain.sum(-1,keepdim=True)
            w=torch.cat((remain,last.clamp_min(0)),1)
            joint=right[:,15:]
    # A weak numerical residue in the redundant last row is background.
    w=torch.where(w>1.e-6,w,0.)
    total=w.sum(-1,keepdim=True).clamp_min(1.e-7)
    return w,x,y,mx/total,(w*y).sum(-1,keepdim=True)/total,joint


def taps(code,hint,arm):
    w,x,y,mx,my,z=available(code,arm)
    n=len(w)
    r=hint.shape[1]
    expand=lambda a:a[:,None].expand(n,r,16)
    cue=(hint.float()/15.)[:,:,None].expand(n,r,16)
    across=(cue-expand(mx))*expand(y-my)
    error=cue-expand(x)
    # Supplied candidate contacts include a coarse comparison of sides
    # and a local distance. There is no supplied sign of association.
    features=torch.stack((expand(w/w.amax(1,keepdim=True).clamp_min(1.e-7)),cue,
                           expand(y),across,across.sign(),expand(z),expand(mx*my),
                           error,error.abs()),-1)
    return features.clamp(-1.,1.),expand(y*15).round().long(),expand(w>0)


class Reader(nn.Module):
    def __init__(self,family):
        super().__init__()
        width=41 if family=="C" else 16
        self.sense=nn.Sequential(Unit(family,9,width),nn.Linear(width,1))
        assert sum(p.numel() for p in self.parameters())==1313

    def forward(self,x,valid):
        return self.sense(x).squeeze(-1).masked_fill(~valid,-1.e4)

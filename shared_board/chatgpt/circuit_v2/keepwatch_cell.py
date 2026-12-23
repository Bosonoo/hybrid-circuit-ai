"""KEEPWATCH adds an owner-line receptor and a permission voltage to the marked menu."""
from typing import NamedTuple
import numpy as np
import torch
from torch import nn

ROWS,COLS=16,576
W=6
FRAMES=("rc","gru","instant")
COUNTS={"rc":249,"gru":259,"instant":241}
FIXED=("leave","lock","difference")
MODES=FRAMES+FIXED


def light(rgb):
    """The reference interface has a marked owner line and a visible coloured pointer."""
    band=rgb[68:68+ROWS,80:80+COLS]
    assert band.shape==(ROWS,COLS,3) and band.dtype==np.uint8
    blue=np.all(band==(24,80,160),axis=-1)
    red=np.all(band==(187,50,90),axis=-1)
    # Unknown is a negative current. Never restore a hidden pixel from a label.
    return np.where(blue|red,-1,band[...,1].astype(np.int16))


def currents(anchor,present):
    """A receptive field in fixed screen coordinates. No letter lookup."""
    assert anchor.shape==present.shape and anchor.shape[1:]==(ROWS,COLS)
    n=len(anchor)
    mask=(anchor<0)|(present<0)
    d=np.abs(np.subtract(present,anchor,dtype=np.float32))
    d[mask]=0.
    d*=1./255.
    peak=d.max((1,2))
    total=d.mean((1,2))
    # Compare small changes to the local background and to the strongest change.
    local=d.reshape(n,4,4,144,4).mean((2,4)).max((1,2))
    above=np.maximum(d-.16,0.)
    mass=above.sum((1,2))
    area=(above>.35).sum((1,2))
    covered=mask.sum((1,2))
    x=np.column_stack((peak,np.tanh(24*total),local,np.tanh(mass/8.),
                       np.tanh(area/6.),np.minimum(1.,covered/81.)))
    return torch.from_numpy(x.astype(np.float32))


class Contact(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.m=dict(rc=8,gru=6,instant=16)[kind]
        if kind=="gru":
            self.wire=nn.GRUCell(W,self.m)
        else:
            self.wire=nn.Linear(W+(self.m if kind=="rc" else 0),2*self.m)
        self.grant=nn.Linear(self.m,1)
        assert sum(p.numel() for p in self.parameters())==COUNTS[kind]

    def step(self,x,h):
        if self.kind=="gru":
            updated=self.wire(x,h)
        else:
            z=torch.cat((x,h),dim=1) if self.kind=="rc" else x
            g,b=self.wire(z).chunk(2,dim=1)
            prior=h if self.kind=="rc" else torch.zeros_like(h)
            updated=prior+g.sigmoid()*(b.tanh()-prior)
        return self.grant(updated).squeeze(1),updated

    def forward(self,x,start=None):
        prior=x.new_zeros((len(x),self.m)) if start is None else start
        log=[]
        for t in x.unbind(1):
            v,prior=self.step(t,prior)
            log.append(v)
        return torch.stack(log,1),prior


class State(NamedTuple):
    writer:object
    image:np.ndarray
    permit:torch.Tensor


def compare(x,mode,model=None,initial=None):
    if mode in FRAMES:
        assert model is not None and mode==model.kind
        return model(x,initial)
    if mode=="leave":
        sign=torch.ones_like(x[:,:,0])
    elif mode=="lock":
        sign=-torch.ones_like(x[:,:,0])
    elif mode=="difference":
        before=torch.ones(len(x),1) if initial is None else initial
        sign=torch.where(x[:,:,0]>0,-1.,1.)
        sign=torch.cummin(torch.cat((before,sign),1),1).values[:,1:]
    else:
        raise ValueError("arm")
    return sign,sign[:,-1:]


def proposal(rgb,old,raw,mode,model):
    frame=light(rgb)
    seen=frame if old.image is None else old.image
    x=currents(seen[None],frame[None])[:,None]
    drive,h=compare(x,mode,model,old.permit)
    level=float(drive[0,0].sigmoid())
    # This discrete edge is an actuator contract. A release on the
    # original menu still commits, even when motion and pressure are zero.
    allow=bool(level>=.5)
    return raw if allow else np.zeros_like(raw),seen.copy(),h,level


class Actor:
    """Composition for the old marked approach. No trajectory replay in move."""
    def __init__(self,hand,mode,wire):
        assert mode in MODES
        self.hand,self.mode,self.wire=hand,mode,wire

    def ready(self,prev=None):
        return State(self.hand.ready(prev),None,None)

    def move(self,rgb,s):
        raw,m=self.hand.move(rgb,s.writer)
        action,image,h,grant=proposal(rgb,s,raw,self.mode,self.wire)
        return (action,grant),State(m,image,h)

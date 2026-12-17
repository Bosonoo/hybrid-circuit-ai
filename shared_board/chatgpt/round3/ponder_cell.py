"""R3PONDER. Four competing actions read one R3SWITCH pulse.

The clock, command interpreter and physical outputs keep running under
the previous rule. A fitted contact can request time, ask, report the
existing response or withhold it. No new state persists across ticks.
"""
from pathlib import Path
import sys
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_model import Unit
from trail import beat,think,Packet,OUT,HOME,checksum
from switch_cell import make as core
from ponder_world import CODE,EVENTS,DIMS,TICKS,GAP,fingerprint

WAIT,ASK,REPORT,DECLINE=range(4)
NAMES=("wait","ask","report","decline")
ARMS=("V","P","J","S","N","R")
TAGS=tuple(f+a+str(i) for i in range(1,4) for f in "CG" for a in ARMS)
WIDTH=dict(C=50,G=36)
COST=.04
FEE=.32
CHANNELS=84


class Decision(NamedTuple):
    choice:torch.Tensor
    chance:torch.Tensor
    consequence:torch.Tensor


def taps(st,readout):
    # Four visual keys for every learned terminal. Compare the stored
    # picture at a terminal with the three present patches. This is
    # analog current, not a supplied location, word, count or time.
    v=st.charge
    occupied=st.sensory.links[...,-1].clamp(0.,1.)
    landed=v*occupied
    send=st.conductance.sum(-1).clamp(0.,1.)
    moving=v*send
    left=v*(1.-send)*(1.-occupied)
    stored=st.sensory.links[...,:16]
    image=st.image.unflatten(-1,(4,16)).transpose(1,2)
    unit=lambda z:F.normalize(z,dim=-1,eps=1.e-5)
    sim=unit(stored) @ unit(image).transpose(-1,-2)
    light=(landed[...,None]*(18.*sim).softmax(-1)).sum(-2).transpose(1,2)
    echo=torch.cat((light,left.sum(-1)[:,None]),1)
    a,b=v.topk(2,-1).values.unbind(-1)
    c,d=landed.topk(2,-1).values.unbind(-1)
    delta=(v.unsqueeze(-2) @ st.conductance).squeeze(-2)-moving
    stats=torch.stack([v.sum(-1),moving.sum(-1),landed.sum(-1),left.sum(-1),
        v.square().sum(-1),landed.square().sum(-1),moving.square().sum(-1),
        delta.abs().sum(-1)*.5,delta.amax(-1),-delta.amin(-1),a,b,c,d],-1).mean(1)
    null=F.pad(v.new_zeros((len(v),3)),(0,1),value=1.)
    image=F.pad(st.image,(0,0,0,1))
    raw=readout.point.softmax(-1)
    # Bound each input to the range used by the RC units.
    return torch.cat((image,echo,raw[...,None],null[...,None],
                      stats[:,None,:].expand(-1,4,-1)),-1).clamp(-1.,1.)


class Contact(nn.Module):
    def __init__(self,family):
        super().__init__()
        h=WIDTH[family]
        self.cell=Unit(family,CHANNELS,h)
        self.evidence=nn.Linear(h,1)
        self.value=nn.Linear(h*2,4)
        self.seen=nn.Linear(h,DIMS)

    def forward(self,x):
        h=self.cell(x)
        p=self.evidence(h).squeeze(-1)
        utility=self.value(torch.cat((h.mean(-2),h.amax(-2)),-1))
        # Every arm has this projection. No projection can feed back
        # predicted labels, future frames, or action values into a pulse.
        return Decision(utility,p,F.normalize(self.seen(h),dim=-1,eps=1.e-5))

    def loss(self,x,utility,truth,effect,sample,arm):
        a,p,y=self(x)
        all_q=(a-utility).square()
        q=all_q.gather(1,sample[:,None]).mean() if arm=="R" else all_q.mean()
        if arm=="V":
            # One convex combination of physical effects. The target is
            # the one observed page. No CE target for the mixing weights.
            mix=(p.softmax(-1)[...,None]*effect).sum(-2)
            wanted=effect[torch.arange(len(p),device=p.device),truth]
            forecast=(mix-wanted).square().sum(-1).mean()
        else:
            forecast=F.cross_entropy(p,truth)
        desired=effect.roll(1,0) if arm=="S" else effect
        aux=1.-(y*desired).sum(-1).mean()
        loss=q+(0. if arm=="N" else .25)*forecast+(.25 if arm in "JS" else 0.)*aux
        return loss,torch.stack((q,forecast,aux)).detach()


def sample(net,st):
    reported=net.output(st)
    x=taps(st,reported)
    actions=[v.argmax(-1) for v in reported]
    return x,torch.cat((actions[0][:,None],actions[1],actions[2]),1)


def numeric(st):
    return (*st.sensory,*st[1:])


def recover(st):
    return type(st)(type(st.sensory)(*(v.clone() for v in st.sensory)),
                    *(v.clone() for v in st[1:]))


def traces(net,task):
    # The environment only supplies the next packet. Score action timing
    # later, after recording every possible stopping position. Ask elicited
    # at any of ticks 0..8 gets its reply at the scheduled eighth boundary.
    intro=net.observe(task.intro)
    starts=(None,0,0,1,2,None,None)
    records=[]
    completed=[]
    for j,origin in enumerate(starts):
        before=intro if origin is None else completed[origin]
        st=net.observe(Packet(*(v[:,j:j+1] for v in task.triggers)),recover(before))
        values=[]
        for step in range(TICKS):
            if step:
                st=beat(st)
            values.append(sample(net,st))
        completed.append(st)
        records.append(tuple(torch.stack(x,1) for x in zip(*values,strict=True)))
    assert len(records)==len(EVENTS) and GAP==TICKS-1
    x,report=[torch.stack(z,1) for z in zip(*records,strict=True)]
    return x,report,fingerprint(numeric(completed[0]))


def replay(report,task):
    site=report[...,0]
    i=torch.arange(len(site))[:,None,None]
    read=site.clamp_max(2)
    named=report[...,1:4].eq(task.spelling[i,read]).all(-1)
    ink=report[...,4:].eq(task.draw[i,read]).all(-1)
    exact=(named&ink&site.lt(3))
    match=site[...,None]==task.key[:,:,None]
    good=(match&exact[...,None]).float().mean(-1)
    # Compare actual complete physical responses on both continuations.
    # A wrong or incomplete response scores -1, a correct one +1.
    # Asking has the stipulated price of a new observation with an
    # informative teacher. Its realized quality is checked separately.
    refuse=(task.key[:,:,0]==3).float()[:,:,None].expand_as(good)
    reply=good*2.-1.
    sorry=refuse*2.-1.
    ask=1.-FEE-refuse
    best=torch.stack((reply,sorry,ask),-1).amax(-1)
    # Each continuation is priced with the best later physical response.
    # Waiting once at a settled state simply loses the cost of one tick.
    after=best[...,-1]
    future=[after-COST]
    for t in reversed(range(1,TICKS)):
        after=torch.maximum(best[...,t],future[-1])
        future.append(after-COST)
    wait=torch.stack(future[::-1],-1)
    reward=torch.stack((wait,ask,reply,sorry),-1)
    return reward,good,match.any(-1)&site.lt(3),named&site.lt(3),ink&site.lt(3)

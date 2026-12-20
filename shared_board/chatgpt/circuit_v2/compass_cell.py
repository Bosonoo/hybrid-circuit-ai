"""One frozen hand circuit and learned response wires in the same transition.

Only rgb, the recurrent state, and learned parameters enter this module.
There are no desired answers, fixed button locations, turn labels or teachers.
"""
import torch
import numpy as np
from torch import nn
from district_world import vision

MODES=("direct","held")
PARENTS=("both","gru")
TEMP=4.
SOFT=18.


def image(rgb):
    # Retinal taps from DISTRICTR, plus centre and glyph of the left and
    # right blue components. Assume a 3 by 5 label in each lower hemifield.
    h=vision(rgb)
    n=len(h)
    loc=[]
    for k in (0,1):
        sm=rgb[:,16:,32*k:32*(k+1),2]
        y=sm.max(2).argmax(1)
        x=sm.max(1).argmax(1)
        assert (y<=15).all() and (x<=29).all()
        crop=sm[np.arange(n)[:,None,None],y[:,None,None]+np.arange(5)[None,:,None],
                x[:,None,None]+np.arange(3)[None,None,:]]
        h[:,45+15*k:60+15*k]=crop.reshape(n,-1)/255.
        loc.append(np.column_stack((x+1+32*k,y+18)))
    return torch.from_numpy(h),torch.from_numpy(np.stack(loc,1).astype(np.float32))


def bind(previous,answer,mode,intervention=""):
    assert mode in MODES
    feed=(TEMP*answer).softmax(-1)
    ready=previous.sum(1,keepdim=True)>.5
    q=feed if mode=="direct" else torch.where(ready,previous,feed)
    if intervention=="clear":
        return torch.zeros_like(q)
    if intervention=="sham":
        q=q[torch.arange(len(q))]
    elif intervention=="swap":
        q=q[torch.arange(len(q))^1]
    else:
        assert not intervention
    return q


class Pathway(nn.Module):
    def __init__(self):
        super().__init__()
        self.learn=nn.Linear(15,6)
        self.go=nn.Linear(15,1)
        self.mix=nn.Linear(6,48)
        self.hand=nn.Linear(48,3)
        with torch.no_grad():
            self.hand.bias[2]=-2.

    def forward(self,light,uv,intent):
        cap=self.learn(light[:,45:75].reshape(-1,2,15))
        evidence=(cap.softmax(2)*intent.unsqueeze(1)).sum(2)
        side=SOFT*evidence
        on=self.go(light[:,15:30]).squeeze(-1)
        centre=(side.softmax(-1).unsqueeze(-1)*uv).sum(1)
        cursor=(light[:,79:]+1.)*light.new_tensor([31.5,17.5])
        offset=(centre-cursor)/6.
        x=torch.cat((offset,offset.tanh(),offset.norm(dim=1,keepdim=True),1.-light[:,78:79]),1)
        raw=self.hand(torch.nn.functional.silu(self.mix(x)))
        drive=torch.cat((raw[:,:2].tanh(),raw[:,2:3].sigmoid()),1)
        return drive*on.sigmoid()[:,None],raw,cap,side,on


def respond(core,net,mode,volts,intention,matrix,rgb,intervention=""):
    light,positions=image(rgb)
    assert light[:,75].eq(0).all()
    with torch.no_grad():
        old,logits,updated=core.one(light,volts,matrix)
        key=bind(intention,logits[:,3:],mode,intervention)
    signals=net(light,positions,key)
    return updated,key,signals,old,logits[:,3:]


def chase(core,xy,matrix,rgb):
    # The original moving source is present. It has its own familiar drive.
    drive=torch.from_numpy(vision(rgb))
    assert drive[:,75].gt(0).all()
    return core.one(drive,xy,matrix)


def tick(core,net,mode,old,rgb,matrix,intervention=""):
    v,q=old
    # Synchronous batches all display the same type of scene. No latent
    # phase switch is read. The rule uses the visible red point.
    red=rgb[:,:,:,0].max((1,2))>0
    assert red.all() or not red.any()
    if red.all():
        move,raw,v=chase(core,v,matrix,rgb)
        return move,(v,torch.zeros_like(q)),None,raw[:,3:]
    v,q,response,legacy,identity=respond(core,net,"direct" if mode=="base" else mode,
                                         v,q,matrix,rgb,intervention)
    move=legacy if mode=="base" else response[0]
    return move,(v,q),response,identity

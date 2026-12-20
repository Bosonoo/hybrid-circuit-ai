"""SIGNPOST. Signed local holds vs a matched gated recurrent update.

All persistent task variables live in one tuple. A green cursor and blue
rims are part of the visual instrument. Nothing here knows the right answer.
"""
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from signpost_world import WIDTH,HEIGHT,CHECK_X,CHECK_Y,QX,QY

KINDS=("signed","gru")
SIZE=32
GAIN=14.


def see(rgb):
    assert rgb.dtype==np.uint8 and rgb.shape[1:]==(HEIGHT,WIDTH,3)
    n=len(rgb)
    b=rgb[...,2]
    g=rgb[...,1].reshape(n,-1)
    z=g.argmax(1)
    pointer=np.column_stack((z%WIDTH,z//WIDTH)).astype(np.float32)
    level=g[np.arange(n),z].astype(np.float32)/255.
    options=[]
    centres=[]
    flags=[]
    for s in (0,1):
        patch=b[:,16:,32*s:32*s+32]
        peak=patch.max((1,2))
        flags.append(peak>0)
        y=patch.max(2).argmax(1)+16
        x=patch.max(1).argmax(1)+32*s
        x=x.clip(32*s,32*s+25)
        y=y.clip(16,HEIGHT-7)
        detail=b[np.arange(n)[:,None,None],y[:,None,None]+np.arange(1,6)[None,:,None],
                    x[:,None,None]+np.arange(1,6)[None,None,:]]
        options.append(detail.reshape(n,25).astype(np.float32)/255.)
        centres.append(np.column_stack((x+3,y+3)))
    visible=np.column_stack(flags).all(1)
    def mark(x,y):
        return b[:,y:y+5,x:x+3].reshape(n,15).astype(np.float32)/255.
    return tuple(map(torch.from_numpy,(np.stack(options,axis=1),np.stack(centres,axis=1).astype(np.float32),
           visible,pointer,level,mark(CHECK_X,CHECK_Y),mark(QX,QY))))


class State(NamedTuple):
    memory: torch.Tensor
    eligibility: torch.Tensor
    held: torch.Tensor


class Stamp(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind=kind
        self.picture=nn.Linear(25,SIZE)
        self.gates=nn.GRUCell(SIZE+15,SIZE)

    def initial(self,n):
        w=self.picture.weight
        return State(w.new_zeros(n,SIZE),w.new_zeros(n,SIZE),w.new_zeros(n,2))

    def encode(self,tiles):
        return self.picture(tiles*2.-1.).tanh()

    def update(self,memory,key,mark):
        # Same gate arithmetic and number of learned currents. The comparison
        # changes only the final integration, using signed input conductance.
        n=self.gates
        x=torch.cat((key,mark),dim=-1)
        r,z,v=F.linear(x,n.weight_ih,n.bias_ih).chunk(3,-1)
        a,b,c=F.linear(memory,n.weight_hh,n.bias_hh).chunk(3,-1)
        proposal=(v+c*(r+a).sigmoid()).tanh()
        keep=(z+b).sigmoid()
        if self.kind=="gru":
            return proposal+keep*(memory-proposal)
        rate=1.-keep
        return (1.-rate*key.abs())*memory+(rate*key)*proposal

    def logits(self,values,memory):
        return GAIN*(values*memory.unsqueeze(-2)).mean(-1)

    def examples(self,picked,flashes,queries):
        encoded=self.encode(picked)
        m=self.initial(picked.size(1)).memory
        states=[]
        for k,f in zip(encoded.unbind(),flashes.unbind(),strict=True):
            m=self.update(m,k,f)
            states.append(m)
        current=torch.stack([*states[:4],states[3],states[-1]])
        return self.logits(self.encode(queries),current)

    def tick(self,hand,image,state):
        tiles,centres,shown,cursor,level,feedback,prompt=see(image)
        values=self.encode(tiles)
        seen=feedback.amax(1)>0.
        m=state.memory
        if bool(seen.any()):
            updated=self.update(m,state.eligibility,feedback)
            m=torch.where(seen[:,None],updated,m)
        score=self.logits(values,m)
        aim=F.one_hot(score.argmax(1),2).float()
        keep=torch.where(state.held.sum(1,keepdim=True)>.5,state.held,aim)
        held=keep*shown[:,None]
        destination=(held.unsqueeze(-1)*centres).sum(1)
        delta=(destination-cursor)/6.
        x=torch.cat((delta,delta.tanh(),delta.norm(dim=1,keepdim=True),1.-level[:,None]),1)
        raw=hand.hand(F.silu(hand.mix(x)))
        volts=torch.cat((raw[:,:2].tanh(),raw[:,2:3].sigmoid()),1)*hand.go(prompt).sigmoid()
        # Wired visual silence contact. Always record precontact voltages too.
        current=volts*shown[:,None]
        drop=seen[:,None] | (shown[:,None] & (state.held.sum(1,keepdim=True)<.5))
        e=torch.where(drop,0.,state.eligibility)
        outgoing=current[:,2:3]>=.65
        e=torch.where(outgoing,(values*held.unsqueeze(-1)).sum(1),e)
        return current,State(m,e,held),volts,score

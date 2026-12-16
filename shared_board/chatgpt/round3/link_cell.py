"""R3LINK. Coincidence between a word, a focus and an observed image.

All circuits see the same raw line and optionally three aligned colour cards.
The spelling contacts are those in the actual speaker state.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic import Unit,ABC,tokens,encode,receptor
from spelling_current import CHANNELS,POSITIONS,SLOTS

CODE="R3LINK"
ORDINARY,IDENTIFY,DRAW=0,1,2
DIM=12
N=3*DIM+6
WIDTH=dict(C=53,G=31)


def contacts(ids):
    # Current words on the same alphabet, case coding and electrode
    # spacing used by the Z storage rule. Ends do not count as letters.
    line=tokens(ids)
    letters=F.pad(line,(0,POSITIONS-line.shape[-1]))
    after=torch.arange(POSITIONS,device=letters.device).ne(0)
    cue=((letters-ABC["a"])%26)+26*after
    active=(cue[...,None]==torch.arange(CHANNELS,device=ids.device)) & letters.ne(0)[...,None]
    return active.float()


def similarity(raw,bank):
    a=contacts(raw)[...,:52].flatten(2)
    b=bank[...,:52].flatten(2)
    return F.normalize(a,dim=-1) @ F.normalize(b,dim=-1).transpose(-2,-1)


class Coupling(nn.Module):
    def __init__(self,family,known):
        super().__init__()
        self.register_buffer("known",known)
        self.words=nn.Embedding(len(known),DIM,padding_idx=0)
        self.current=Unit(family,N,WIDTH[family])
        self.command=nn.Linear(WIDTH[family],4)
        self.glow=nn.Parameter(torch.tensor(1.5))
        self.log_gain=nn.Parameter(torch.tensor([3.,3.]))
        self.tonic=nn.Parameter(torch.tensor([.6,1.7]))
        with torch.no_grad():
            self.words.weight.mul_(.35)

    def exposure(self,ids,name,light):
        row=tokens(ids)
        eligible=row[...,0].ne(0)
        address=receptor(row,self.known)
        pos=torch.arange(row.shape[1],device=row.device)[None]
        end=eligible.sum(1,keepdim=True)
        features=torch.stack((address.eq(0),row[...,0]>=ABC["A"],
                        pos.expand_as(address).eq(0),pos.eq(end-1),
                        name.amax(-1),light.expand_as(address)),dim=-1).float()
        return address,eligible,features

    def mode(self,indices,valid,features):
        x=self.words(indices).tanh()
        span=F.pad(x,(0,0,1,1))
        v=self.current(torch.cat((span[:,:-2],x,span[:,2:],features),-1))
        gate,action=self.command(v).split((1,3),-1)
        mass=gate.squeeze(-1).masked_fill(~valid,-1.e4).softmax(1)
        return (action*mass[:,:,None]).sum(1)

    def eye(self,swatches,light):
        # One channel carries visible flashes. The other two carry grey
        # ink and the blue starting dot. No card index enters the circuit.
        gain=self.glow.clamp(-2.,4.).exp()
        attend=(gain*light).softmax(-1)
        signal=(attend[...,None]*swatches).sum(-2)
        return signal*light.amax(-1,keepdim=True)

    def votes(self,similarities):
        # Two sets of eight currents, one driven by sight and one by
        # hearing. Either can lose to a learned resting contact.
        rival=self.tonic.sigmoid().view(1,2,1).expand(len(similarities),-1,-1)
        gain=self.log_gain.clamp(1.,6.).exp().view(1,2,1)
        return gain*torch.cat([similarities,rival],-1)

    def compare(self,query,image,name):
        view=(F.normalize(query,dim=-1)[:,None]*F.normalize(image,dim=-1)).sum(-1)
        live=image.square().sum(-1)>1.e-6
        return self.votes(torch.stack((view,name.amax(1)*live),1))

    def sense(self,ids,rgb,previous,bank):
        # RGB here is (pointer, ink, origin). Coordinates of the three
        # crops are fixed and shared between teaching and query events.
        light=rgb[:,:,0].flatten(2).amax(-1)
        image=self.eye(rgb[:,:,1:].flatten(2),light)
        contact=similarity(ids,bank)
        message=self.mode(*self.exposure(ids,contact,light.amax(1,keepdim=True)))
        mode=message.argmax(-1)
        current=self.compare(image,previous.flatten(2),contact)
        j=torch.arange(len(mode),device=mode.device)
        contest=current[j,(mode-1).clamp_min(0)]
        choice=contest.argmax(-1)
        candidate=contest[:,:SLOTS].argmax(-1)
        return mode,choice,candidate,image.view_as(previous[:,0]),light.amax(-1),message,current

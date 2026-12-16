"""R3LINKR. Shared word evidence and a live alternative for null requests."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_cell import Coupling as Prior,Unit,similarity,N,SLOTS

CODE="R3LINKR"
WIDTH={"C":60,"G":37}


class Coupling(Prior):
    def __init__(self,family,known):
        super().__init__(family,known)
        self.shared=nn.Embedding(len(known),12,padding_idx=0)
        self.current=Unit(family,N+16,WIDTH[family])
        self.command=nn.Linear(WIDTH[family],4)
        with torch.no_grad():
            self.shared.weight.mul_(.1)

    def mode(self,indices,valid,features):
        x=self.words(indices).tanh()
        span=F.pad(x,(0,0,1,1))
        # Learned lexical conductances pooled over the utterance plus
        # the maximum analogue evidence, OOV, capital, and pointer flags.
        active=valid[...,None]
        common=(self.shared(indices)*active).sum(1,keepdim=True).tanh()
        peak=(features*active).amax(1,keepdim=True)
        global_drive=torch.cat([common,peak[...,:2],peak[...,4:]],-1)
        v=self.current(torch.cat((span[:,:-2],x,span[:,2:],features,
                                  global_drive.expand(-1,x.shape[1],-1)),-1))
        gate,action=self.command(v).split((1,3),-1)
        mass=gate.squeeze(-1).masked_fill(~valid,-1.e4).softmax(1)
        return (action*mass[:,:,None]).sum(1)

    def sense(self,ids,rgb,previous,bank):
        mode,choice,peak,image,flash,message,current=super().sense(ids,rgb,previous,bank)
        # Rejection still selects REST for the actual memory. This is
        # the independent subject drive for forming the speaker input.
        # With no occupied image, all are equal and there is no fallback.
        occupied=previous.flatten(2).square().sum(-1)>1.e-6
        # An image-reference signal cannot cross an unlit receptor.
        # A remembered image requires at least one charged row.
        live=occupied.any(1)
        available=torch.stack((torch.ones_like(live),flash.gt(0.)&live,live),1)
        message=message.masked_fill(~available,-1.e4)
        mode=message.argmax(-1)
        j=torch.arange(len(mode),device=ids.device)
        scores=current[j,(mode-1).clamp_min(0),:SLOTS]
        choice=current[j,(mode-1).clamp_min(0)].argmax(-1)
        peak=scores.masked_fill(~occupied,-1.e4).argmax(-1)
        return mode,choice,peak,image,flash,message,current

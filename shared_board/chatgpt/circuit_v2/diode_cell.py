"""One conditional update of the PARCELR bank. No labels at inference."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_route import Routed
from parcel_cell import State


def words(net,x):
    # Every word participates, including unfamiliar names and punctuation.
    eye=net.listener
    z=eye.letters(x.long()+eye.places)*(x>0).unsqueeze(-1)
    return z.sum(-2)*.5


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(32,64)
        self.polarity=nn.Linear(128,1)

    def forward(self,x,present):
        val=F.silu(self.project(x))
        count=present.sum(-1,keepdim=True).clamp(min=1)
        first=val.masked_fill(~present[...,None],-1e4).amax(-2)
        mean=(val*present[...,None]).sum(-2)/count
        return self.polarity(torch.cat((first,mean),dim=-1)).squeeze(-1)


class Protected(Routed):
    def __init__(self,form):
        super().__init__(form)
        self.contact=Contact()

    def project_event(self,x):
        stimulus,value,_=self.listen(x)
        level=self.contact(words(self,x),x[...,0]>0)
        return stimulus,value,level

    def conditional(self,stimulus,value,level,state):
        live,y=self.event(stimulus,value,state)
        # The fast recurrent voltages carry on in both conditions.
        granted=level>0.
        shared=torch.where(granted[:,None,None],live.bank,state.bank)
        return State(live.slow,shared,state.commits+granted[:,None]),y

    def advance(self,x,state,fresh=True):
        if not fresh:
            return state,state.slow.new_zeros((len(state.slow),3,26))
        a,b,c=self.project_event(x)
        for cue,val,level in zip(a.unbind(1),b.unbind(1),c.unbind(1)):
            state,logits=self.conditional(cue,val,level,state)
        return state,logits.reshape(-1,3,32)[:,:,:26]

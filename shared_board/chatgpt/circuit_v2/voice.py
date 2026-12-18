"""Read native CFB contacts on the way to the ordinary output capacitors.

The experimental projection receives no role, requested name, output step
index, direction of the conversation, or signal from the test harness.
"""
import torch
from torch import nn
from torch.nn import functional as F
from core import WIDTH,VOCAB
from isolate_read import MutedRail
from seam import Dock


PLACES=3
SYMBOLS=8
LINKS=6144
GATES=2*WIDTH+VOCAB


def signal(previous,now,character):
    # Final layer voltages, their predecessor and the present current.
    # The previous voltage is part of every original state.
    return torch.cat((previous,now,character),-1)


class VoiceCore(MutedRail):
    def __init__(self,seed):
        super().__init__(seed)
        self.eligible=nn.Linear(GATES,PLACES)
        self.projection=nn.Parameter(torch.zeros(PLACES,SYMBOLS,LINKS))
        self.offset=nn.Parameter(torch.zeros(PLACES,SYMBOLS))
        # The output column wiring is a property of practice targets only.
        self.register_buffer("ports",torch.zeros(PLACES,SYMBOLS,dtype=torch.long))
        with torch.no_grad():
            self.eligible.weight.zero_()
            self.eligible.bias.zero_()

    def drive(self,a,b,letter,links,on):
        level=self.eligible(signal(a,b,letter))
        largest,index=level.max(-1)
        weight=((largest-.45)*10.).clamp(0.,1.)*on
        # Avoid allocating an independent 8 x 6144 matrix per example.
        scores=F.linear(links,self.projection.flatten(0,1),self.offset.flatten()).reshape(-1,PLACES,SYMBOLS)
        z=torch.arange(len(scores),device=index.device)
        choice=scores[z,index]
        banks=self.ports[index]
        # Physical output with the usual straight-through competition.
        winner=F.one_hot(choice.argmax(1),SYMBOLS).float()
        smooth=(choice*16.).softmax(1)
        pulse=winner+(smooth-smooth.detach())
        current=letter.new_zeros(len(choice),VOCAB).scatter_add(1,banks,pulse)
        return current,weight[:,None],level

    def forward(self,sense,st,text=None,valid=None):
        if text is None:
            return super().forward(sense,st,text,valid)
        # A character changes the charge held for the next character.
        # Preserve that recurrence even for batched, multi-character input.
        assert text.shape[:2]==valid.shape==sense.shape[:2]
        packets=[]
        top=[]
        for k in range(text.shape[1]):
            raw=text[:,k]
            now=F.one_hot(raw,VOCAB).float() if raw.ndim==1 else raw
            active=valid[:,k]
            before=st
            st,_,last=super().forward(sense[:,k:k+1],before,text[:,k:k+1],valid[:,k:k+1])
            pulse,amount,_=self.drive(before.v4,st.v4,now,st.links,active)
            vo=torch.lerp(st.vo,pulse,amount)
            st=st._replace(vo=vo)
            packets.append(vo)
            top.append(last)
        return st,torch.stack(packets,1)*self.cfb.beta.float(),torch.cat(top,1)


class Voice(Dock):
    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=VoiceCore(seed)
        self.core.mix=bank

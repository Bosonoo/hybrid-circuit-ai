"""A single extra label on exactly the same teacher histories as VOICE."""
import torch
from torch import nn
from torch.nn import functional as F
from voice import VoiceCore,signal,VOCAB,GATES
from seam import Dock
from isolate_read import MutedRail


class FollowCore(VoiceCore):
    def __init__(self,seed):
        super().__init__(seed)
        self.follow=nn.Linear(GATES,1)
        self.register_buffer("next_port",torch.zeros(1,dtype=torch.long))
        with torch.no_grad():
            self.follow.weight.zero_()
            self.follow.bias.zero_()

    def drive(self,a,b,letter,links,on):
        current,weight,level=super().drive(a,b,letter,links,on)
        continuation=self.follow(signal(a,b,letter))
        winner=continuation>level.amax(-1,keepdim=True)
        gate=((continuation-.45)*10.).clamp(0.,1.)*on[:,None]
        port=F.one_hot(self.next_port,VOCAB).float()
        return torch.where(winner,port,current),torch.where(winner,gate,weight),torch.cat((level,continuation),1)


class Follow(Dock):
    def __init__(self,seed):
        super().__init__(seed)
        assert type(self.core) is MutedRail
        bank=self.core.mix
        self.core=FollowCore(seed)
        self.core.mix=bank

"""ENDCAP. An adjacent current within the existing 17-way relay, no host policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from treadle_cell import torch,F,nn
from endcap_cases import ARMS


def excitation(x,trace,mode):
    assert mode in ARMS
    _,echo,end,_,live=torch.split(x,(17,15,15,4,1),dim=1)
    previous=trace*live*((echo-.70)/.30).clamp(0.,1.)
    src=previous.reshape(-1,3,5)
    nxt=F.pad(src[:,:,:-1],(1,0))
    back=F.pad(src[:,:,1:],(0,1))
    chosen=(back if mode=="reverse"else nxt).reshape(-1,15)
    gain=(0.,24.,12.,24.)[ARMS.index(mode)]
    excite=(gain*chosen)*((.85-end)/.4).clamp(0.,1.)
    return F.pad(excite,(2,0))


class Link(nn.Module):
    def __init__(self,original,mode):
        super().__init__()
        assert original.arm=="carry"and mode in ARMS
        self.original=original
        self.mode=mode
        self.arm=original.arm

    def forward(self,x,old):
        logits,prior,delta=self.original(x,old)
        boost=excitation(x,old,self.mode)
        current=logits+boost
        return current,current.softmax(1)[:,2:],delta+boost

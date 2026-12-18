"""A fourth row using the prior two receptor positions.

No additional sampling on a tick and no changes to the source image.
The signed activity (-1, 2) applies the same row pitch once more.
Only a reading edge on the marked request surface can continue.
"""
import torch
from torch import nn
from arrive import Arrive
from word_contact import unpack


def advance(scan,proposed,edge,continuation):
    shift=edge&(scan[:,-1:]>.5)
    exhausted=scan[:,-1:]>1.5
    return torch.where(shift,continuation*(~exhausted),proposed)


class FourthLine(Arrive):
    def __init__(self,seed):
        super().__init__(seed)
        wrap=torch.zeros_like(self.row_pos[None,:,0])
        assert wrap.shape==(1,48)
        wrap[0,16]=-1.
        wrap[0,32]=2.
        self.register_buffer("wrap",wrap,persistent=False)
        self.short_only=False

    def tick(self,obs,st,text=None,valid=None,cut=False):
        voltage,live,p=super().tick(obs,st,text,valid,cut)
        if cut or self.short_only:
            return voltage,live,p
        _,_,_,ready,marked=unpack(live.retina)
        reading=(marked>.5)&(ready<.5)&obs.fresh[:,None]&(p.optical[:,34:35]>.5)
        scan=advance(st.scan,live.scan,reading,self.wrap)
        gaze=torch.where(reading,scan @ self.row_pos,live.retina.gaze)
        return voltage,live._replace(scan=scan,retina=live.retina._replace(gaze=gaze)),p


class Open(FourthLine):
    def __init__(self,seed):
        super().__init__(seed)
        self.syntax=nn.Parameter(torch.zeros(6,self.syntax.shape[1]),requires_grad=False)

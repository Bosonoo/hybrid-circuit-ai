"""R3ROLER. A fading, locally consumed context current inside a sentence."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from role_cell import (Lens,Inlet,WORDS,packed,TAGS,OUT,checksum,store,load,fingerprint,build)

CODE="R3ROLER"
ARMS=("left","fade","consume","shuffle")


def trace(signal,can,consume=True):
    q=torch.zeros_like(signal[:,0])
    suppressed=[]
    for i in range(WORDS):
        hit=(q>.30)&can[:,i]
        suppressed.append(hit)
        if consume:
            q=q.masked_fill(hit,0.)
        q=torch.maximum(.70*q,signal[:,i])
    return torch.stack(suppressed,1)


class Span(Inlet):
    def __init__(self,lens,word,gain,kind,control):
        super().__init__(lens,word,gain,kind)
        # Share the two immutable address masks. No second text reader.
        self.register_buffer("front",control.front)
        self.register_buffer("back",control.back)

    def row(self,word,frame):
        if self.kind=="left":
            return super().row(word,frame)
        z=Lens.row(self,word,frame)
        key=packed(word)
        index=torch.searchsorted(self.symbol,key)
        excite=((self.symbol[index]==key)&(self.weight[index]>.75)).float()
        can=(self.front[word[...,0]*32+word[...,1]]&self.back[word[...,2]]&word[...,3].eq(0))
        silent=trace(excite,can,self.kind!="fade")
        out=z.clone()
        out[:,45:54]=z[:,45:54].masked_fill(silent&z[:,-1:].eq(0),0.)
        return out

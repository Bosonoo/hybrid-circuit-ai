"""An explicit device alphabet and a reproducible sampling current."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cell import GlyphPort

RETURN=97
TEMP=.8
SAMPLE=155271


def initialize(seed):
    return torch.Generator().manual_seed(SAMPLE+seed).get_state()


def choose(scores,prng,mask=None):
    assert scores.shape==(4096,) and scores.device.type=="cpu"
    gen=torch.Generator().set_state(prng)
    x=scores.float()/TEMP
    if mask is not None:
        x=x.masked_fill(~mask,-torch.inf)
    p=x.softmax(-1)
    assert torch.isfinite(p).all()
    k=int(torch.multinomial(p,1,generator=gen))
    return k,gen.get_state()


class SheetAlphabet(GlyphPort):
    def __init__(self,file):
        super().__init__(file)
        visible={chr(i) if i!=32 else chr(288):i-32 for i in range(32,127)}
        visible[chr(266)]=RETURN
        book=json.loads(file.read_bytes())["model"]["vocab"]
        for word,k in book.items():
            if word and all(c in visible for c in word):
                self.output[k+8]=np.array([visible[c] for c in word],np.int16)
        self.mask=torch.tensor([j==3 or v is not None for j,v in enumerate(self.output)])
        assert self.mask[3] and self.mask[8:].sum()>=96 and not self.mask[:3].any()

    def audit(self,reader):
        for j,row in enumerate(self.output):
            if row is None:
                continue
            raw="".join("\n" if k==RETURN else chr(32+int(k)) for k in row)
            assert raw==reader.decode([j])

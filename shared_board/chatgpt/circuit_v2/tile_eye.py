"""Equal-size local code for acknowledged print in the V2 page circuit.

One charge per four-by-four subfield. Downweight occluded subfields in
the optical comparison. Does not edit the display, body or gesture policy.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from joined import Joined
from page import header
from settle import freeze


def blocks(x):
    return x.reshape(-1,4,4,2,4).transpose(2,3).reshape(-1,8,16)


def clear_cells(net,obs,st):
    target=st.scan @ net.row_pos
    delta=(target-obs.cursor.round())[:,None,:]+net.spots
    return delta.abs().amax(2)>1.


class TileContacts:
    def __init__(self,seed):
        super().__init__(seed)
        gen=torch.Generator().manual_seed(8900371)
        basis=torch.rand(1,8,16,generator=gen)+.05
        self.register_buffer("tile_basis",basis/basis.sum(-1,keepdim=True),persistent=False)

    def compress(self,samples):
        v=samples/samples.amax(1,keepdim=True).clamp_min(.025)
        return .1+.9*(blocks(v)*self.tile_basis).sum(-1)

    def adapt(self,obs,stroke,st):
        clear=blocks(clear_cells(self,obs,st)).all(-1)
        visual=self.compress(stroke)
        bank=st.recent.reshape(len(stroke),64,8)
        diff=(visual[:,None]-bank).square()*clear[:,None]
        # A zeroed bank is below the optical baseline on every field.
        response=torch.exp(-4000000.*diff.sum(2))
        return reilluminate(self,stroke,response,header(obs.pixels)[:,None])


def reilluminate(net,stroke,conduct,on):
    size=conduct.sum(1,keepdim=True)
    evoked=net.articulate(F.pad(conduct/size.clamp_min(1.e-6),(1,0)))
    gain=size.clamp_max(1.)*on
    return stroke+gain*(evoked-stroke)


class Tiled(TileContacts,Joined):
    pass


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    a=p.parse_args()
    freeze(a.checkpoint,a.name,cls=Tiled,stage="pulse_tiles",parent=Joined,
           title="masked comparison of eight local projections")

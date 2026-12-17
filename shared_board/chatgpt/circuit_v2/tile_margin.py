"""Use the competition margin as support for a temporary optical link."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

from page import header
from settle import freeze
from tile_eye import Tiled,blocks,clear_cells


class MarginContact:
    def adapt(self,obs,stroke,st):
        clear=blocks(clear_cells(self,obs,st)).all(-1)
        visual=self.compress(stroke)
        bank=st.recent.reshape(len(stroke),64,8)
        diff=(visual[:,None]-bank).square()*clear[:,None]
        conduct=torch.exp(-4000000.*diff.sum(2))
        size=conduct.sum(1,keepdim=True)
        evoked=self.articulate(F.pad(conduct/size.clamp_min(1.e-6),(1,0)))
        strongest=conduct.topk(2,dim=1).values
        margin=strongest[:,:1]-strongest[:,1:]
        gain=margin*header(obs.pixels)[:,None]
        return stroke+gain*(evoked-stroke)


class Margin(MarginContact,Tiled):
    pass


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    a=cli.parse_args()
    freeze(a.checkpoint,a.name,cls=Margin,stage="pulse_margin",parent=Tiled,
           title="masked optical contacts, use margin between strongest two")

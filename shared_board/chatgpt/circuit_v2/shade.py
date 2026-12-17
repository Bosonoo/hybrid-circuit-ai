"""V2SHADE. Discard light obscured by the known hand at each reading site."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from page import Page,header
import assembly
import checkpoint as ck
from focus import savefit


class Shade(Page):
    def __init__(self,seed):
        super().__init__(seed)
        y,x=torch.meshgrid(torch.arange(-8,8),torch.arange(-4,4),indexing="ij")
        self.register_buffer("spots",torch.stack((x,y),-1).reshape(1,128,2).float(),persistent=False)

    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        target=st.scan @ self.row_pos
        delta=(target-obs.cursor.round())[:,None,:]+self.spots
        clear=delta.abs().amax(2)>1.
        crop=p.local[:,3:5,0].flatten(1)
        # Up to three of the eight upper paper samples may be covered.
        reference=crop[:,:8].sort(1).values[:,3:4]
        val=(crop-reference).abs()*clear
        if self.glyph_cut:
            val=val*0.
        fresh=val/val.amax(1,keepdim=True).clamp_min(.025)
        glyph=torch.where(header(obs.pixels)[:,None],fresh,t[:,64:192])
        return torch.cat((t[:,:64],glyph,t[:,192:]),1)


def make(name,checkpoint):
    parent,d=assembly.load(checkpoint,"cpu")
    assert type(parent) is Page
    net=Shade(parent.core.seed)
    net.load_state_dict(parent.state_dict(),strict=True)
    net.core.refresh()
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    savefit(net,d,folder,checkpoint,"rehearse_shade",
            dict(learned=0,active="own pointer rejection, upper paper reference"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    make(**vars(p.parse_args()))

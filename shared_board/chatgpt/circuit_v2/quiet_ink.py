"""A local sensitivity calibration before normalising one attended cell."""
import torch
from torch import nn
from page import header
from vista import Room


def contrast(image):
    # Same known checkerboard location used by the narrow scanner.
    mark=image[...,0:16,16:32]
    gain=2*mark.flatten(-2).std(-1,correction=0)
    return gain.clamp_min(.025)


def strength(patch,clear,gain):
    base=patch[...,:8].sort(-1).values[...,3:4]
    power=((patch-base)*clear).square().mean(-1)
    return power.sqrt()/gain.clamp_min(.025)


def contact(level,coeff):
    return (coeff[0]+coeff[1]*level).sigmoid()


def inhibit(glyph,level,on,coeff):
    amplitude=contact(level,coeff)
    use=(amplitude>=.5)|~on
    return glyph*use[...,None]


class QuietInk(Room):
    def __init__(self,seed):
        super().__init__(seed)
        self.sensitivity=nn.Parameter(torch.zeros(2),requires_grad=False)

    def currents(self,obs,p,st):
        original=super().currents(obs,p,st)
        centre=st.scan @ self.row_pos
        delta=(centre-obs.cursor.round())[:,None,:]+self.spots
        clear=delta.abs().amax(2)>1.
        patch=p.local[:,3:5,0].flatten(1)
        level=strength(patch,clear,contrast(obs.pixels[:,0]))
        glyph=inhibit(original[:,64:192],level,header(obs.pixels),self.sensitivity)
        return torch.cat((original[:,:64],glyph,original[:,192:]),1)

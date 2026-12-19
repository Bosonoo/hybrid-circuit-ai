"""A pigment contact sensitive to bounded vertical contrast in a horizontal ribbon."""
from torch.nn import functional as F
import torch


def vertical(rgb,agreement):
    # Full 128-square local image. Only the top sixteen rows can feed this contact.
    # No position, selected colour index or information from the examiner is used.
    x=rgb[:,:,:23]
    pad=F.pad(x,(0,0,7,0),mode="replicate")
    y=x[:,:,:16]
    top=(y-pad[:,:,:16]).abs().amax(1)
    bottom=(y-x[:,:,7:23]).abs().amax(1)
    contrast=(255.*torch.minimum(top,bottom)).clamp(0.,1.)
    return F.pad(agreement[:,:16]*contrast,(0,0,0,112))

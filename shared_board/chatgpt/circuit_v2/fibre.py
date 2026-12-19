"""Resample the seen portion of an occluded subcell in the registered mark only."""
import torch
import torch.nn.functional as F


def samples(view,body):
    """Match the integer lattice used by pane_sizes.resample."""
    j=torch.arange(32,device=body.device)
    delta=(j*view[:,2:3].long()+15)//16
    point=body.round().long()-view[:,:2].long()
    x=(point[:,:1]-delta[:,16:32]).abs()<=1
    y=(point[:,1:2]-delta[:,:16]).abs()<=1
    return x[:,None]&y[:,:,None]


def replace_hidden(values,occluded):
    n,c=values.shape[:2]
    cells=values.reshape(n,c,4,4,4,4)
    blind=occluded.reshape(n,1,4,4,4,4)
    count=(~blind).sum((3,5),keepdim=True)
    visible=cells.masked_fill(blind,0.).sum((3,5),keepdim=True)
    means=visible/count.clamp_min(1)
    result=torch.where(blind&(count>0),means,cells)
    return result.reshape_as(values)


def repair(pixels,view,registered,body):
    measured=samples(view,body)
    # The colour title bar has its marker above the view. Leave it alone.
    enabled=(view[:,5]>.5)&(registered[:,5]>.5)&(view[:,1]==registered[:,1])
    hidden=measured&enabled[:,None,None]
    rect=pixels[:,:,:16,16:32]
    replacement=replace_hidden(rect,hidden)
    top=torch.cat((pixels[:,:,:16,:16],replacement,pixels[:,:,:16,32:]),-1)
    return torch.cat((top,pixels[:,:,16:]),-2)

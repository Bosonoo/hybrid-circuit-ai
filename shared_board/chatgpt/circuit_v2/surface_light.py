"""A robust local viewing statistic. No privileged input."""
import torch
from paint_proof import sample


def middle(rgb):
    n=len(rgb)
    green=rgb[:,1].reshape(n,16,8,16,8).transpose(2,3).reshape(n,16,16,64)
    z=green.median(3).values
    dx=(z[:,:,1:]-z[:,:,:-1]).abs()
    dy=(z[:,1:]-z[:,:-1]).abs()
    receipt=sample(rgb,rgb[:,:,0,0])[0]
    return torch.cat((dx.mean(1),dy.mean(2),receipt.float()),1)

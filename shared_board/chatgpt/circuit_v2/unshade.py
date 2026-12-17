"""A masked visual reconstruction from an aligned supervised optical lesson.

The circuit receives the same 128 light samples, its current scan state
and its physical pointer. There is no string, target, font, frame buffer
or cursor-free screen in this transition.
"""
import torch
from torch import nn
import torch.nn.functional as F
from linked import Axis
from page import VOCAB,header
from tile_eye import clear_cells


WIDTH=128
FACES=2
CLASSES=VOCAB+1
LIMIT=1.-5.e-6
GAP=1.e-4


def sight(samples):
    # Same first eight paper samples as the inherited visual circuit.
    sheet=samples[:,:8].sort(1).values[:,3:4]
    x=(samples-sheet).abs()
    return x/x.amax(1,keepdim=True).clamp_min(.025)


def restore(x,visible,projections):
    """Compare only supported samples after least-squares contrast fitting.

    Normalised squared agreement is invariant to a scalar gain. Pool
    agreement by letter before computing the best-versus-second margin.
    A genuinely blank letter and a covered non-blank can collide.
    Retain the old read for ties and mismatches, recording that ambiguity.
    """
    v=visible.to(x.dtype)
    observed=v*x
    power=observed.square().sum(1,keepdim=True)
    weights=projections.flatten(0,1)
    overlap=F.linear(observed,weights)
    present=F.linear(v,weights.square())
    squared=overlap.square()/(power*present).clamp_min(1.e-10)
    blank=(power<=1.e-7)&(present<=1.e-7)
    agreement=torch.where(blank,1.,squared)
    by_symbol=agreement.reshape(-1,FACES,CLASSES).amax(1)
    pair=by_symbol.topk(2,dim=1).values
    margin=pair[:,:1]-pair[:,1:2]
    confident=(pair[:,:1]>LIMIT)&(margin>GAP)
    eligible=~visible.all(1,keepdim=True)
    index=agreement.argmax(1)
    response=weights[index]
    return response,confident&eligible,margin,pair[:,:1],index%CLASSES


class Completion:
    def __init__(self,seed):
        super().__init__(seed)
        self.patterns=nn.Parameter(torch.zeros(FACES,CLASSES,WIDTH),requires_grad=False)

    def adapt(self,obs,stroke,st):
        former=super().adapt(obs,stroke,st)
        visible=clear_cells(self,obs,st)
        value,enable,_,_,_=restore(stroke,visible,self.patterns)
        active=enable&header(obs.pixels)[:,None]&obs.fresh[:,None]
        return torch.where(active,value,former)


class Unshade(Completion,Axis):
    pass

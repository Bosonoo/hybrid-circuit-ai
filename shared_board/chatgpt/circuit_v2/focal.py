"""Two separable optical projections driven by the sharpness of the mark.

The model gets no rendering method. The marker contact comes from the
same native remeasurement already used by the position competition.
"""
import torch
from torch import nn
from pane_field import WIDTH,HEIGHT,NATIVE
from phase_field import Neighbour


WIDTHS=(20,24)
TAPS=7
MAX_SIDE=192


def bins(k,device=None):
    x=torch.arange(NATIVE,device=device)
    center=(k*x+15)//16
    return (center[:,None]+torch.arange(TAPS,device=device)-TAPS//2).clamp(0,k*8-1)


def raw_area(pixels,view):
    # Use the same physical aperture, at most 192 by 192. For smaller
    # views the optical edge is replicated and never includes a neighbour.
    side=(view[:,2:3].long()*8).clamp(128,192)
    u=torch.minimum(torch.arange(MAX_SIDE,device=view.device)[None,:],side-1)
    x=(view[:,:1].long()+u).clamp(0,WIDTH-1)
    y=(view[:,1:2].long()+u).clamp(0,HEIGHT-1)
    idx=(x[:,None,:]+WIDTH*y[:,:,None]).flatten(1)
    samples=pixels.flatten(2).gather(2,idx[:,None].expand(-1,3,-1))
    return samples.reshape(len(view),3,MAX_SIDE,MAX_SIDE)


def project(v,idx,kernel):
    n,c,h,_=v.shape
    taps=idx.flatten(1)[:,None,None].expand(-1,c,h,-1)
    values=v.gather(3,taps).reshape(n,c,h,NATIVE,TAPS)
    return (values*kernel[:,None,None]).sum(-1)


def nominal(raw,side):
    t=torch.arange(NATIVE,device=raw.device)
    pixels=(t*side[:,None]+15)//16
    n=len(raw)
    index=(pixels[:,None,:]+MAX_SIDE*pixels[:,:,None]).flatten(1)
    v=raw.flatten(2).gather(2,index[:,None].expand(-1,3,-1))
    return v.view(n,3,NATIVE,NATIVE)


def optical(raw,side,peak,where,remap,level):
    before=nominal(raw,side)
    band=(side==24).long()
    select=where.index_select(0,band)
    kernel=remap.index_select(0,band)
    sharp,blur=level.index_select(0,band).unbind(1)
    fraction=((sharp-peak)/(sharp-blur).clamp_min(1.e-5)).clamp(0.,1.)
    drive=((fraction-.1)/.8).clamp(0.,1.)*(side>16)
    x=project(raw,select,kernel)
    clean=project(x.transpose(2,3),select,kernel).transpose(2,3).clamp(0.,1.)
    clean=torch.where((side>16)[:,None,None,None],clean,before)
    after=before+drive[:,None,None,None]*(clean-before)
    return before,clean,after,drive


class Focal(Neighbour):
    def __init__(self,seed):
        super().__init__(seed)
        self.remap=nn.Parameter(torch.zeros(2,NATIVE,TAPS),requires_grad=False)
        self.levels=nn.Parameter(torch.zeros(2,2),requires_grad=False)
        self.register_buffer("offsets",torch.stack([bins(k) for k in WIDTHS]),persistent=False)

    def patch(self,pixels,view):
        raw=raw_area(pixels,view)
        side=view[:,2].long().clamp(16,24)
        return optical(raw,side,view[:,3],self.offsets,self.remap,self.levels)[2]

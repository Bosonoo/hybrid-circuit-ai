"""Normalise evidence on visible samples. Cursor position comes from the body."""
import torch
from torch.nn import functional as F

import glance


def mask(light,cursor):
    # Relative to the full local view, not the bottom strip.
    n,h,w=light.shape[0],light.shape[-2],light.shape[-1]
    x=torch.arange(w,device=light.device)
    y=torch.arange(h,device=light.device)+128-h
    u,v=cursor.round().unbind(1)
    inside=(x[None,:]-u[:,None]).abs()<=1
    side=(y[None,:]-v[:,None]).abs()<=1
    return (~(inside[:,None,:]&side[:,:,None]))[:,None].to(light.dtype)


def box(x,k):
    return F.avg_pool2d(x,k,1,divisor_override=1)


def moments(light,visible):
    x=light-.5
    return torch.cat((visible,x*visible,x.square().sum(1,keepdim=True)*visible),1)


def mean_and_spread(summary):
    n=summary[:,:1].clamp_min(1.)
    m=summary[:,1:4]/n
    scatter=(summary[:,4]/n[:,0]-m.square().sum(1)).clamp_min(0.)
    return m,scatter


def maps(light,kernel,cursor):
    assert light.shape[1:]==(3,glance.HEIGHT,128)
    n=len(light)
    known=mask(light,cursor)
    stack=moments(light,known)
    local=box(stack,11)
    avg,variance=mean_and_spread(local)
    unit=kernel[:1]-kernel[:1].mean()
    unit=unit/unit.norm().clamp_min(1.e-6)
    a,b=F.conv2d(known,torch.cat((unit,unit.square()))).unbind(1)
    norm=(b-a.square()/local[:,0].clamp_min(1.)).clamp_min(0.)
    cross=F.conv2d(stack[:,1:4].reshape(3*n,1,glance.HEIGHT,128),unit)
    product=cross.reshape(n,3,glance.HEIGHT-10,118)-avg*a[:,None]
    power=product.square().sum(1)
    correlation=(power/(norm*variance*local[:,0]).clamp_min(.02)).clamp(0.,1.).sqrt()
    icons=F.pad(((correlation-.83)/.14).clamp(0.,1.),(5,5,5,5))
    core=box(stack,15)[:,:,2:-2,2:-2]
    centre,_=mean_and_spread(core)
    ring,spread=mean_and_spread(box(stack,19)-core)
    difference=(ring-centre).square().sum(1).sqrt()
    borders=F.pad(((difference-2.5*spread.sqrt()-.32)/.14).clamp(0.,1.),(9,9,9,9))
    return icons,borders


def measure(light,kernel,cursor):
    return glance.spatial(*maps(light[:,:,-glance.HEIGHT:],kernel,cursor))

"""Native candidate generation around the hand, using only the supplied body estimate."""
import torch
from pane_field import WIDTH,HEIGHT
from phase_field import choice
import mark_field


def receptive(light,body):
    # One shared native view per tick, without wraparound along either axis.
    u=torch.arange(-24,25,device=light.device)
    x,y=body.round().long().unbind(1)
    h=light.size(-2)
    w=light.size(-1)
    xx=(x[:,None]+u).clamp(0,w-1)
    yy=(y[:,None]+u).clamp(0,h-1)
    address=xx[:,None,:]+yy[:,:,None]*w
    crop=light.flatten(1).gather(1,address.flatten(1)).reshape(len(x),49,49)
    blank=u.abs()<=1
    clear=(~(blank[None]&blank[:,None])).to(light.dtype)
    return crop,clear


def squares(crop,k):
    # Top left can be from -k to +1 inclusive when cursor half-width is one.
    near=crop[...,24-k:25+k,24-k:25+k]
    return near.unfold(-2,k,1).unfold(-2,k,1).reshape(-1,(k+2)**2,k*k)


def examine(patch,clear,body,template,extent=(WIDTH,HEIGHT)):
    k=template.size(-1)
    d=torch.arange(-k,2,device=patch.device)
    delta=torch.cartesian_prod(d,d).flip(1)
    xy=body.round().long()[:,None]+delta[None]
    x,y=xy.unbind(-1)
    valid=(x>=0)&(y>=0)&(x<=extent[0]-k)&(y<=extent[1]-k)
    unblocked=squares(clear,k)
    live,var=mark_field.normal(squares(patch,k),unblocked)
    kernel,_=mark_field.normal(template.reshape(1,1,k*k),unblocked)
    strength=(live*kernel).sum(-1).abs()
    score=torch.where(valid&(var>=.015**2),strength,0.)
    return xy,score,torch.full_like(x,k)


def locate(light,peaks,body=None):
    if body is None:
        return mark_field.locate(light,peaks)
    patch,clear=receptive(light,body)
    signals=[]
    for xy,w,k,template in peaks:
        x,y=xy.unbind(-1)
        dx=body[:,0:1].round()-x
        dy=body[:,1:2].round()-y
        touch=(dx>=-1)&(dy>=-1)&(dx<=k)&(dy<=k)
        # Each touched candidate has an identical placement below. Avoid
        # re-counting the original contaminated response as a rival.
        signals.append((xy,w.masked_fill(touch,0.),k))
        signals.append(examine(patch,clear,body,template))
    return choice(signals)

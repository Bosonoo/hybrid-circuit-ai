"""Remeasure the same proposed optical peaks using the body's visible area."""
import torch
import torch.nn.functional as F
import pane_field as field
import sites
import phase_field


def normal(v,mask):
    weight=mask.sum(-1,keepdim=True).clamp_min(1.)
    delta=(v-(v*mask).sum(-1,keepdim=True)/weight)*mask
    mass=delta.square().sum(-1,keepdim=True)
    return delta*mass.clamp_min(1.e-8).rsqrt(),(mass/weight).squeeze(-1)


def visible(light,candidates,reference,body):
    n=len(body)
    k=reference.shape[-1]
    j=torch.arange(k*k,device=body.device)
    x=candidates[:,:,0,None]+j%k
    y=candidates[:,:,1,None]+j//k
    idx=(x+field.WIDTH*y).flatten(1)
    values=light.flatten(1).gather(1,idx).reshape(n,-1,k*k)
    u,v=body.round().unbind(1)
    blocked=(x-u[:,None,None]).abs()<=1
    blocked=blocked&((y-v[:,None,None]).abs()<=1)
    mask=(~blocked).to(values.dtype)
    subject,var=normal(values,mask)
    exemplar,_=normal(reference.reshape(1,1,-1),mask)
    return (subject*exemplar).sum(-1).abs()*(var>=.015**2)


def candidates(light,kernel):
    out=[]
    half=F.avg_pool2d(light,2)
    for k in (16,20,24):
        template,response=sites.response(half,kernel,k)
        points=phase_field.local_candidates(response,sites.width(k))
        xy,strength,width=sites.contacts(light,template,points)
        out.append((xy,strength,width,template))
    return out


def locate(light,peaks,body=None):
    signals=[]
    for xy,w,k,template in peaks:
        if body is not None:
            # Preserve the original operation, even numerically, where no sample is hidden.
            x,y=xy.unbind(-1)
            dx=body[:,0:1].round()-x
            dy=body[:,1:2].round()-y
            touch=(dx>=-1)&(dy>=-1)&(dx<=k)&(dy<=k)
            w=torch.where(touch,visible(light,xy,template,body),w)
        signals.append((xy,w,k))
    return phase_field.choice(signals)

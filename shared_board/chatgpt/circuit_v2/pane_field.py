"""An owner pane can move inside 1280 by 720 RGB observations.

A printed registration mark has a known relation to the paper. A
polarity-invariant local current is fitted from marked patches. No screen
labels, title strings, target points or application state are accepted.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F
from rejoin import Rejoin,Stitch


Focus=namedtuple("Focus",Stitch._fields+("lens",))
WIDTH=1280
HEIGHT=720
NATIVE=128
PEAKS=8
THRESHOLD=.96


def unit(x):
    centered=x-x.mean((-2,-1),keepdim=True)
    return centered/centered.square().sum((-2,-1),keepdim=True).clamp_min(1.e-8).sqrt()


def locations(image,small,limit=PEAKS):
    """Pooled coarse receptor. Coordinates are native upper left pixels."""
    k=small.shape[-1]
    mu=F.avg_pool2d(image,k,1)
    variance=(F.avg_pool2d(image.square(),k,1)-mu.square()).clamp_min(.015**2)
    z=F.conv2d(image,unit(small)).abs()/(k*variance.sqrt())
    strongest=F.max_pool2d(z,9,1,4)
    score=z.masked_fill(z<strongest,-1.)
    indices=score.flatten(1).topk(limit,1).indices
    x=indices%z.size(-1)
    y=indices//z.size(-1)
    return 2*torch.stack((x,y),-1)


def remeasure(light,sites,receptor):
    """Gather a 3 by 3 neighbourhood of native, full-precision samples."""
    n=len(sites)
    k=receptor.shape[-1]
    delta=torch.arange(9,device=sites.device)
    offset=torch.stack((delta%3,delta//3),-1)-1
    options=(sites[:,:,None]+offset).reshape(n,-1,2)
    x=options[:,:,0].clamp(0,WIDTH-k)
    y=options[:,:,1].clamp(0,HEIGHT-k)
    point=torch.arange(k*k,device=sites.device)
    idx=(x+WIDTH*y)[:,:,None]+(point%k+WIDTH*(point//k))
    values=light.flatten(1).gather(1,idx.flatten(1)).reshape(n,-1,k,k)
    magnitude=(unit(values)*unit(receptor)).sum((-2,-1)).abs()
    contrast=values.var((-2,-1),unbiased=False)>=.015**2
    weights=magnitude*contrast
    return torch.stack((x,y),-1),weights


def strongest(candidates,scores,k):
    peak=scores.argmax(1,keepdim=True)
    position=candidates.gather(1,peak[:,:,None].expand(-1,-1,2)).squeeze(1)
    strength=scores.gather(1,peak)
    far=(candidates-position[:,None]).abs().amax(2)>8
    rival=(scores*far).amax(1,keepdim=True)
    size=8*k
    start=position-torch.stack((k,k*0),1)
    x,y=start.unbind(1)
    whole=(x>=0)&(y>=0)&(x+size<=WIDTH)&(y+size<=HEIGHT)
    found=(strength>=THRESHOLD)&(rival<THRESHOLD)&whole[:,None]
    return torch.cat((start.float(),k[:,None].float(),strength,rival,found),1)


def sample_native(pixels,view):
    # A real measurement at each projected pixel. Invalid sites emit only
    # the global neutral illumination, independent of the examiner.
    peak=view[:,:2].long()
    t=torch.arange(NATIVE,device=peak.device)
    x=(peak[:,:1]+t).clamp(0,WIDTH-1)
    y=(peak[:,1:2]+t).clamp(0,HEIGHT-1)
    indices=(x[:,None,:]+WIDTH*y[:,:,None]).flatten(1)
    patch=pixels.flatten(2).gather(2,indices[:,None].expand(-1,3,-1))
    return patch.reshape(len(peak),3,NATIVE,NATIVE)


class Frame(Rejoin):
    centred=False

    def __init__(self,seed):
        super().__init__(seed)
        self.marker=nn.Parameter(torch.zeros(1,1,16,16),requires_grad=False)

    def initial(self,n):
        st=super().initial(n)
        return Focus(*st,st.held.new_zeros(n,7))

    def dimensions(self,st):
        d=super().dimensions(st)
        d["state"]["lens"]=7
        return d

    def locate(self,light):
        reduced=F.avg_pool2d(light,2)
        sites=locations(reduced,F.avg_pool2d(self.marker,2))
        points,scores=remeasure(light,sites,self.marker)
        return strongest(points,scores,sites[:,0,0]*0+16)

    def patch(self,pixels,view):
        return sample_native(pixels,view)

    def observe_field(self,obs,st):
        light=obs.pixels.mean(1,keepdim=True)
        measured=self.locate(light)
        if self.centred:
            # Keep the control graph on device during a captured step.
            z=torch.zeros_like(measured[:,0])
            measured=torch.stack((z+(WIDTH-NATIVE)//2,z+(HEIGHT-NATIVE)//2,z+16,z+1,z,z+1),1)
        fresh=obs.fresh[:,None]
        view=torch.where(fresh,measured,st.lens[:,:6])
        age=torch.where(fresh,obs.age[:,None],st.lens[:,6:]+obs.elapsed[:,None])
        lens=torch.cat((view,age),1)
        enabled=view[:,5:6]>.5
        neutral=light.mean((-2,-1),keepdim=True).expand(-1,3,NATIVE,NATIVE)
        window=torch.where(enabled[:,:,None,None],self.patch(obs.pixels,view),neutral)
        scale=(view[:,2:3]/16.).clamp_min(1.)
        position=((obs.cursor-view[:,:2])/scale).clamp(1.,126.)
        relative=obs._replace(pixels=window,cursor=position,displacement=obs.displacement/scale)
        return relative,lens

    def tick(self,obs,st,text=None,valid=None,cut=False):
        shape=obs.pixels.shape[-2:]
        if shape==(HEIGHT,WIDTH):
            local,update=self.observe_field(obs,st)
        elif shape==(NATIVE,NATIVE):
            local,update=obs,st.lens
        else:
            raise ValueError("Unsupported optical dimensions")
        y,nxt,p=super().tick(local,st,text,valid,cut)
        return y,Focus(*nxt,update),p

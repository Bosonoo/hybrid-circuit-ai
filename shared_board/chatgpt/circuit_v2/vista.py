"""One shared state for optical recovery, paint washes and conversation."""
import torch
from torch import nn
from sites import Sites
from union_model import Union
from pane_field import HEIGHT,WIDTH,NATIVE


HEIGHT_BAR=20


class Vista(Sites,Union):
    """The display is either the narrow fixture or a full, moving window."""


def sample_mark(rgb,view):
    # The target is the *measured* location of the mark. Read native samples
    # from its interior. Never use a renderer address, corner or tag.
    k=view[:,2].long().clamp(16,24)
    u=torch.arange(NATIVE//8,device=rgb.device)
    at=(u[None]*k[:,None]+15)//16
    x=(view[:,:1].long()+k[:,None]+at).clamp(0,WIDTH-1)
    y=(view[:,1:2].long()+at).clamp(0,HEIGHT-1)
    idx=(y[:,:,None]*WIDTH+x[:,None,:]).flatten(1)
    return rgb.flatten(2).gather(2,idx[:,None,:].expand(-1,3,-1))


def opponent(mark):
    return (mark[:,0]-mark[:,2]).abs().flatten(1).mean(1)


def tint(mark,coeff):
    return (coeff[0]+coeff[1]*opponent(mark)).sigmoid()


def landing(measured,signal):
    x,y,k,peak,other,certain=measured.unbind(1)
    step=(signal>.5).to(y.dtype)*(HEIGHT_BAR*k/16.)
    base=y+step.round()
    evidence=certain*(base+k*8<=HEIGHT)
    return torch.stack((x,base,k,peak,other,evidence),1)


class Room(Vista):
    def __init__(self,seed):
        super().__init__(seed)
        self.tint=nn.Parameter(torch.zeros(2),requires_grad=False)

    def observed_mark(self,obs,light):
        return self.locate(light)

    def observed_patch(self,obs,view,mark):
        return self.patch(obs.pixels,view)

    def observe_field(self,obs,st):
        light=obs.pixels.mean(1,keepdim=True)
        mark=self.observed_mark(obs,light)
        signal=tint(sample_mark(obs.pixels,mark),self.tint)
        aligned=landing(mark,signal)
        valid=obs.fresh[:,None]
        view=torch.where(valid,aligned,st.lens[:,:6])
        age=torch.where(valid,obs.age[:,None],st.lens[:,6:]+obs.elapsed[:,None])
        lens=torch.cat((view,age),1)
        neutral=light.mean((-2,-1),keepdim=True).expand(-1,3,NATIVE,NATIVE)
        crop=self.observed_patch(obs,view,mark)
        pixels=torch.where((view[:,5:6]>.5)[:,:,None,None],crop,neutral)
        scale=(view[:,2:3]/16.).clamp_min(1.)
        # Coordinates describe the sensor. No projection alters the body's
        # physical displacement, physical screen clipping or voltage output.
        local=((obs.cursor-view[:,:2])/scale).clamp(1.,126.)
        return obs._replace(pixels=pixels,cursor=local,displacement=obs.displacement/scale),lens

"""Search a bounded 2-D field for coinciding evidence of application and focus.

Inputs are the inherited single 11 by 11 app filter and actual RGB retinal
values. No list of buttons, channel identity, focus position or layout
is passed to the policy. The 19-pixel outline geometry is supplied.
"""
import torch
from torch.nn import functional as F
from round_trip import RoundTrip


HEIGHT=48


def box(x,k):
    # The averages are computed on unpadded patches only.
    return F.avg_pool2d(x,k,stride=1)


def maps(light,kernel):
    assert light.shape[1:]==(3,HEIGHT,128)
    # Contrast around the local mean in each colour channel. Squared
    # projection is invariant to foreground sign or colour rotation.
    b=len(light)
    x=light-.5
    centered=kernel[:1]-kernel[:1].mean()
    unit=centered/centered.norm().clamp_min(1.e-6)
    projection=F.conv2d(x.flatten(0,1)[:,None],unit).view(b,3,HEIGHT-10,118)
    power=projection.square().sum(1)
    variance=121.*(box(x.square().sum(1,keepdim=True),11)[:,0]-box(x,11).square().sum(1))
    correlation=(power/variance.clamp_min(.02)).clamp(0.,1.).sqrt()
    icon=F.pad(((correlation-.83)/.14).clamp(0.,1.),(5,5,5,5))
    # Divide a square into its centre and its surrounding two-pixel rim.
    # Require a distinct, spatially consistent signal around all four sides.
    moments=torch.cat((x,x.square().sum(1,keepdim=True)),1)
    inner=box(moments,15)[:,:,2:-2,2:-2]
    ring=(361.*box(moments,19)-225.*inner)/136.
    here=ring[:,:3]
    contrast=(here-inner[:,:3]).square().sum(1).sqrt()
    scatter=(ring[:,3]-here.square().sum(1)).clamp_min(0.).sqrt()
    rim=F.pad(((contrast-2.5*scatter-.32)/.14).clamp(0.,1.),(9,9,9,9))
    return icon,rim


def peaks(field):
    # Suppress only the immediate neighbours of this same physical feature.
    n,h,w=field.shape
    strength,index=field.flatten(1).max(-1)
    y=torch.arange(h,device=field.device)
    x=torch.arange(w,device=field.device)
    other=(y[None,:,None]-index[:,None,None]//w).abs()>9
    far=(x[None,None,:]-index[:,None,None]%w).abs()>9
    rival=(field*(far|other)).amax((1,2))
    return strength,rival


def spatial(icon,rim):
    a,b=peaks(icon)
    c,d=peaks(rim)
    local=F.max_pool2d(icon[:,None],9,stride=1,padding=4)[:,0]
    overlap=(local*rim).amax((1,2))
    return torch.stack((torch.ones_like(a),a,b,c,d,overlap),1)


class Glance(RoundTrip):
    def launch_sense(self,light):
        return spatial(*maps(light[:,:,-HEIGHT:],self.filters))

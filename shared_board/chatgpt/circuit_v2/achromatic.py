"""Local luminance current diagnostics. Only raw light and measured hand.

All pooling here is charged at full raster cost, even when the result
fits in 32 x 32 currents. Long flat areas are a digital-screen prior.
"""
import torch
from torch import nn
import torch.nn.functional as F


def luminance(pixels,cursor):
    a=(pixels[:,0]+2.*pixels[:,1]+pixels[:,2])[:,None]*.25
    axis=torch.arange(a.shape[-1],device=a.device)
    dx=(axis-cursor[:,0,None].round()).abs()<=1
    dy=(axis-cursor[:,1,None].round()).abs()<=1
    hide=(dy[:,:,None]&dx[:,None,:])[:,None]
    return a,hide


def contrast(pixels,cursor):
    a,hide=luminance(pixels,cursor)
    # Four opposing surround samples. A uniform line along any axis
    # suppresses a central pixel. Replicate the window at the boundary.
    z=F.pad(a,(11,11,11,11),mode="replicate")
    dif=torch.cat([a-z[:,:,:-22,11:-11],a-z[:,:,22:,11:-11],
                   a-z[:,:,11:-11,:-22],a-z[:,:,11:-11,22:]],1)
    score=torch.maximum(dif.amin(1,keepdim=True),-dif.amax(1,keepdim=True))
    return (score-.012).clamp(0,.35).masked_fill(hide,0.)


def compact(pixels,cursor):
    a,hide=luminance(pixels,cursor)
    h=a.masked_fill(hide,-2.)
    l=(-a).masked_fill(hide,-2.)
    def broad(kernel,pad):
        hi=F.max_pool2d(F.pad(h,pad,mode="replicate"),kernel,1)
        lo=F.max_pool2d(F.pad(l,pad,mode="replicate"),kernel,1)
        flat=(hi+lo).lt(.009)&(hi>=0.)
        return F.max_pool2d(flat.float(),kernel,1,padding=(kernel[0]//2,kernel[1]//2))
    wide=broad((1,11),(5,5,0,0))
    tall=broad((11,1),(0,0,5,5))
    return ((1.-wide)*(1.-tall)*.24).masked_fill(hide,0.)


def opponent(pixels,cursor):
    return (pixels[:,0:1]-pixels[:,2:3]).abs()


def rare(pixels,cursor):
    a,hide=luminance(pixels,cursor)
    light=compact(pixels,cursor)
    bins=(a*255.).round().clamp(0.,255.).long().flatten(1)
    # Fixed shape and integer addition, no histogram state across frames.
    counts=torch.zeros((len(a),256),device=a.device,dtype=torch.int32)
    counts.scatter_add_(1,bins,(~hide).int().flatten(1))
    frequency=counts.gather(1,bins).reshape_as(a)
    return light*(frequency<=200)


RULES={"compact":compact,"contrast":contrast,"opponent":opponent,"rare":rare}


def install(model,rule):
    # A pure transfer test. Mix the new opponent current symmetrically
    # on the red and blue internal rails. The luminance remains unchanged.
    from sensor import Retina
    class Receptor(Retina):
        def sample(self,obs,prev):
            r,g,b=obs.pixels.unbind(1)
            mono=(r-b).abs().amax((1,2))<.008
            bias=.5*RULES[rule](obs.pixels,obs.cursor)[:,0]*mono[:,None,None]
            rails=torch.stack((r+bias,g,b-bias),1)
            return super().sample(obs._replace(pixels=rails),prev)
    with torch.random.fork_rng(devices=[]):
        module=Receptor().to(model.retina.grid.device)
    module.load_state_dict(model.retina.state_dict())
    module.train(model.retina.training)
    model.retina=module
    return model

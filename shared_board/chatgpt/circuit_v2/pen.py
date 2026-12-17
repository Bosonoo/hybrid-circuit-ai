"""Learn two signed direction currents during an active stroke.

The old readout supplies the velocity magnitude, brake and entire device.
No teacher, target, simulator status, saved direction or answer is used.
"""
import torch
import torch.nn.functional as F
import contract as io
from turn import Turn


def bend(drives,hint,mix):
    old=io.limited(io.speed(drives))/io.CAP
    mag=old.norm(dim=-1,keepdim=True)
    proposal=F.normalize(hint,dim=1,eps=1.e-7)
    combined=old*(1.-mix[:,None])+proposal*mag*mix[:,None]
    direction=F.normalize(combined,dim=1,eps=1.e-7)
    result=torch.where(combined.norm(dim=1,keepdim=True)>1.e-7,mag*direction,old)
    x,y=result.unbind(1)
    rails=.5+.5*torch.stack((x,-x,y,-y),1)
    # Inactive trials must have the exact original output levels, including
    # the old neutral band and any common-mode voltage on opposed leads.
    levels=torch.where((mix>0)[:,None],rails.clamp(0.,1.),drives[:,:4])
    return torch.cat((levels,drives[:,4:]),1)


class Pen(Turn):
    features=404

    def __init__(self,seed):
        super().__init__(seed)
        self.tip=torch.nn.Linear(self.features,2)
        torch.nn.init.zeros_(self.tip.weight)
        torch.nn.init.zeros_(self.tip.bias)

    def activity(self,after,p):
        return 2.*after.charges.v4-1.

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,after,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,after,p
        strength=self.redirect(obs,st)*obs.buttons[:,0]
        gap=(after.retina.centre-obs.cursor).norm(dim=-1)
        mix=strength*((gap-3.)/3.).clamp(0.,1.)*(after.retina.strength>.008)*obs.fresh
        tilt=self.tip(self.activity(after,p))
        output=y._replace(drives=bend(y.drives,tilt,mix))
        return output,after,p

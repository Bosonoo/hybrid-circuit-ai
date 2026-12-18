"""Local spatial inhibition and a surface contact trained under ink.

Both are tested independently of the existing text and pressure pathways.
Use no hidden UI metadata in the recurrent transition.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F
from desk import Desk,compare,currents,stimulus
from rearm import Cross
from well import neighbours


def isolated(activity):
    # Eight-bit white paint and a near-white background can both agree
    # with a requested colour. Prefer bounded regions of support. A seven
    # pixel radius is a hand-chosen scale, with the same rule everywhere.
    pad=F.pad(activity,(7,7,7,7),mode="replicate")
    along=torch.maximum(pad[:,:-14,7:-7],pad[:,14:,7:-7])
    across=torch.maximum(pad[:,7:-7,:-14],pad[:,7:-7,14:])
    return (activity-torch.maximum(along,across)).clamp_min(0.)


class PaperLight(Cross):
    """Just re-fit the sheet row. No algorithm change."""


class Bounded(Cross):
    def spectral(self,obs,st):
        normal=super(Desk,self).spectral(obs,st)
        rgb=obs.pixels
        mix,_,icon,tool,palette,canvas,_,_=currents(st)
        w=self.filters.flip(0) if self.scramble else self.filters
        maps=compare(rgb,w)
        a,b=maps[:,0],maps[:,1]
        response=self.compare(self.predict(st),rgb)
        colour=neighbours(isolated(response),obs.cursor)
        power=(a*icon[:,:,None]+b*tool[:,:,None]+colour*palette[:,:,None]).clamp(0.,1.)
        # The actual frame contains the pointer. Keep the tiny occlusion.
        x=self.strip-obs.cursor[:,0,None].round()
        y=self.strip-obs.cursor[:,1,None].round()
        hide=(x[:,None,:].abs()<=1)&(y[:,:,None].abs()<=1)
        power=power.masked_fill(hide,0.)
        field=stimulus(rgb,power)
        return normal+mix[:,:,None,None]*(field-normal)


class Studio(Bounded):
    """Both the changed optical contact and the changed sheet weights."""

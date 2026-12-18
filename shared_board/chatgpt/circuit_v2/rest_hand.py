"""One physical permission for initiating a hand movement.

Integrate the visual state on every exposure. An already measured motion
may continue. A resting hand needs one fresh frame to start moving.
"""
import torch
from seam import Dock


def current(drives,fresh,applied):
    moving=applied.ne(0.).any(1)
    gate=(moving|fresh)[:,None]
    return torch.cat((drives[:,:4],drives[:,4:5]*gate),1)


class Rest(Dock):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,live,p=super().tick(obs,st,text,valid,cut)
        if cut:
            return y,live,p
        return y._replace(drives=current(y.drives,obs.fresh,obs.displacement)),live,p

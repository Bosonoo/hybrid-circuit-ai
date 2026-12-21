"""HESITATER. Four neutral coefficients and no new persistent state."""
import torch
from torch import nn
from torch.nn import functional as F
from notepad_cell import THRESHOLD


def blend(menu,scope,ready):
    use=(scope.sigmoid()*2.-1.).clamp_min(0.)
    mass=menu[:,1]+menu[:,3]
    return torch.stack((menu[:,0],torch.lerp(menu[:,1],mass*ready.sigmoid(),use),
                  menu[:,2],torch.lerp(menu[:,3],mass*(-ready).sigmoid(),use)),1)


class Level(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust=nn.Parameter(torch.zeros(4))

    def forward(self,menu,scope,ready):
        gain=self.adjust[::2].clamp(-2.,2.).exp()
        p=scope*gain[0]+self.adjust[1]
        q=ready*gain[1]+self.adjust[3]
        return blend(menu,p,q),p,q


class Scale(nn.Module):
    def __init__(self,old,lesson):
        super().__init__()
        self.source=old
        self.lesson=lesson

    def forward(self,info):
        _,p,q=self.source(info)
        return self.lesson(info.menu,p,q)


def loss_for(model,menu,scope,ready,labels,pairs):
    adjusted,access,reliable=model(menu,scope,ready)
    eligible=labels>=0
    target=labels==1
    strength=torch.where(target,adjusted[:,1],adjusted[:,3])
    # Error retains a gradient inside the hard action dead band. Even
    # certainty cannot exceed the amount already left for either action.
    margin=F.softplus(10.*(THRESHOLD-strength))
    signed=torch.where(target,reliable,-reliable)
    risk=margin+.25*F.softplus(-signed)
    main=.5*(risk[eligible].mean()+risk[pairs].mean())
    # Calibrate the scope of the estimate separately from the success
    # labels. Preserve both destinations on unrelated turns.
    access_loss=F.binary_cross_entropy_with_logits(access,eligible.float(),
        weight=torch.where(eligible,1.,3.))
    old=blend(menu,scope,ready)
    preserve=(adjusted[~eligible,1]-old[~eligible,1]).square().mean()
    loss=main+.25*access_loss+8.*preserve+.001*model.adjust.square().sum()
    return loss,(main,access_loss,preserve),(strength.ge(THRESHOLD)&eligible).sum()

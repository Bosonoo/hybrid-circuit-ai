"""The REST revision closes the new-key contacts on a repeated exposure."""
import torch
from rest_hand import Rest


def inhibit(y,fresh):
    ok=fresh[:,None]
    keys=torch.cat((torch.where(ok,y.keys[:,:1],1.),torch.where(ok,y.keys[:,1:],0.)),1)
    return y._replace(keys=keys,modifiers=torch.where(ok,y.modifiers,0.))


class RestKeys(Rest):
    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,live,p=super().tick(obs,st,text,valid,cut)
        return inhibit(y,obs.fresh),live,p

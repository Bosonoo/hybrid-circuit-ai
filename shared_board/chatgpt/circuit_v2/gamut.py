"""Three shared link currents predict colour. No palette or text labels here."""
import torch
from torch import nn
from ink_current import Pigment
from page import header
from word_contact import identify


class Gamut(Pigment):
    def __init__(self,seed):
        super().__init__(seed)
        self.reflectance=nn.Linear(6144,3,bias=False)
        nn.init.zeros_(self.reflectance.weight)
        self.reflectance.requires_grad_(False)
        self.collapsed=False

    def predict(self,st):
        return self.reflectance(st.charges.links.flatten(1)-.5)

    def compare(self,colour,image):
        error=image-colour[:,:,None,None]
        if self.collapsed:
            distance=(error[:,0]-error[:,2]).abs()*(.5**.5)
        else:
            distance=error.square().sum(1).sqrt()
        return ((.10-distance)/.06).clamp(0.,1.)

    def spectral(self,obs,st):
        inherited=super().spectral(obs,st)
        rgb=obs.pixels
        _,word,ready=self.bias(st)
        enabled=identify(rgb[:,1,:8,:8].flatten(1))&~header(rgb)[:,None]&obs.fresh[:,None]
        gain=((word-.6)*5.).clamp(0.,1.)*enabled*ready
        response=self.compare(self.predict(st),rgb)
        # The old hand measures the absolute value of one contrast
        # difference. Carry a local spectral agreement on those rails.
        centre=(rgb[:,0]+rgb[:,2])*.5
        mid=centre+response*(.5-centre)
        stimulus=torch.stack((mid+.40*response,rgb[:,1],mid-.40*response),1)
        return inherited+gain[:,:,None,None]*(stimulus-inherited)

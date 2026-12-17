"""V2DRAFTR. Separate a family's activation from permission within the family."""
import torch
import torch.nn.functional as F
from draft import contacts,Draft,DraftEye,UNIT


class RefocusEye(DraftEye):
    def plan(self,x):
        energy=self.intent(contacts(x))
        current=energy[:,:1].clamp(0.,1.)*energy[:,7:8].clamp(0.,1.)
        strength=((current-.6)*5.).clamp(0.,1.)
        strength=strength*((1.5-x[:,-1:])*4.).clamp(0.,1.)
        unit=F.normalize(energy[:,1:3],dim=1,eps=1.e-6)
        extent=UNIT*energy[:,3:4].clamp(0.,1.5)
        return strength,unit*extent,energy[:,4:]


class Refocus(Draft):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=RefocusEye()

"""One 404-wide CFB with an extra set of synapses onto its last layer.

No scene, task identifier or teacher label is available in this module.
Device levels are read from the existing final-layer voltages.
"""
from typing import NamedTuple
import torch
from torch import nn
from sensor import Vision,Retina,Packet
from clocked import Grounded

# owner patch, 32 optical signals, contact traces and instantaneous values
FEATURES=64+32+6+6


class ToolVision(NamedTuple):
    surface: torch.Tensor
    seen: torch.Tensor
    centre: torch.Tensor
    gaze: torch.Tensor
    strength: torch.Tensor
    trace: torch.Tensor
    clock: torch.Tensor
    start: torch.Tensor
    peaks: torch.Tensor
    activity: torch.Tensor


class ToolEye(Retina):
    def start(self,n):
        return ToolVision(*super().start(n),self.grid.new_zeros(n,6))

    def aperture(self,obs,centres):
        # Trade the third 8 x 8 peripheral check for a fixed owner cue
        # aperture in this toy UI. Other windows cannot supply that patch.
        xy=torch.cat((centres[:,:4],torch.full_like(centres[:,4:5],4.)),1)
        return super().aperture(obs,xy)

    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        patch=p.local[:,5,0].reshape(len(obs.cursor),64)
        ink=(patch-patch.mean(1,keepdim=True))*2.
        speed=obs.displacement.norm(dim=1)
        dist=(obs.cursor-v.centre).norm(dim=1)
        held=obs.buttons[:,0]
        # Bounded analogue traces respond to local evidence and actual
        # muscle feedback. There is no detector for a "correct" action.
        raw=torch.stack((held,torch.exp(-speed*4.),torch.exp(-dist),
                        (v.strength*40.).clamp(0.,1.),obs.fresh.float(),
                        (obs.age/.08).clamp(0.,1.)),1)
        activity=prev.activity+.35*(raw-prev.activity)
        cue=torch.cat((ink,p.optical,raw,activity),1)
        # DC-free owner contrast. Blank screens leave the additional
        # injection closed. This is a hand-built port in the toy UI.
        energy=(ink.abs().amax(1,keepdim=True)*1.7).clamp(0.,1.)
        currents=torch.cat((p.optical,cue*energy),1)
        return Packet(p.local,currents,p.body),ToolVision(*v,activity)

    def project_packet(self,p):
        taps=p.optical[...,32:]
        main=super().project_packet(Packet(p.local,p.optical[...,:32],p.body))
        return torch.cat((main,taps),-1)


class ExtraSynapses(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.old=old
        self.contact=nn.Linear(FEATURES,404,bias=False)
        nn.init.zeros_(self.contact.weight)

    def forward(self,sense):
        main=self.old(sense[...,:160])
        if sense.shape[-1]==160:
            return main
        relay=self.contact(sense[...,160:])
        return torch.cat((main[...,:404],main[...,404:]+relay),-1)


class Actuator(Grounded):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=ToolEye()
        self.core.mix=ExtraSynapses(self.core.mix)

    def start_from(self,d):
        weights={("core.mix.old.weight" if name=="core.mix.weight" else name):v
                 for name,v in d["model"].items()}
        result=self.load_state_dict(weights,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys) in (set(),{"core.mix.contact.weight"})
        self.core.refresh()
        return self

    def unlock(self):
        self.requires_grad_(False)
        self.core.mix.contact.requires_grad_(True)
        self.switches.requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

    def sequence(self,packets,charge):
        q,lg,top,motor=super().sequence(packets,charge)
        return q,self.switches(2.*top-1.),top,motor

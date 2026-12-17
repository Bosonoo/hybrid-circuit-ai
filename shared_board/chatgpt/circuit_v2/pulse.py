"""Pulse-sensitive synapses on the single V2SHADE terminal.

A measured release weakens the receptive field currently lit. A visible
change in that pattern restores conductance. There is no stored task ID,
phase counter, desired number of clicks, answer or target location.
"""
import torch
from torch import nn
import torch.nn.functional as F
from actuator import FEATURES
from page import PageEye
from shade import Shade


TRACE=64+5
PROPERTIES=20


class PulseEye(PageEye):
    def start(self,n):
        v=super().start(n)
        return v._replace(activity=F.pad(v.activity,(0,TRACE)))

    def sample(self,obs,prev):
        p,v=super().sample(obs,prev._replace(activity=prev.activity[:,:6]))
        old=prev.activity[:,6:]
        patch=old[:,:64]
        last,grip,wear,recovery,steady=old[:,64:].unbind(1)
        cue=p.local[:,5,0].flatten(1)
        same=(-(cue-patch).square().mean(1)*100000.).exp()
        down=obs.buttons[:,0]
        release=last*(1.-down)
        # Short-term synaptic depression at aligned current. A second
        # release consumes half the remaining conductance, not a token.
        wear=same*(wear+.5*release*(1.-wear))
        recovery=same*(release+(1.-release)*.65*recovery)
        grip=down*(.65*grip+.35)
        r=(obs.cursor-v.centre).norm(dim=1)
        speed=obs.displacement.norm(dim=1)
        near=(1.+(r/1.35).pow(8)).reciprocal()
        slow=(1.+(speed/.30).pow(8)).reciprocal()
        light=(v.strength/.008).clamp(0.,1.)*obs.fresh.float()
        calm=near*slow*light
        steady=calm*(.75*steady+.25)
        trace=torch.stack((down,grip,wear,recovery,steady),1)
        now=torch.cat((v.activity,cue,trace),1)
        # Simple multiplicative contacts. No role or lesson is an input.
        extra=torch.stack((torch.ones_like(down),down,grip,wear,wear.square(),recovery,
                    calm,steady,steady.square(),down*steady,down*calm,grip*steady,
                    slow,near,light,p.optical[:,23],obs.fresh.float(),down*wear,
                    down*recovery,wear*steady),1)
        return p._replace(optical=torch.cat((p.optical,extra),1)),v._replace(activity=now)


class Pulse(Shade):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=PulseEye()
        self.strain=nn.Linear(9*PROPERTIES+1,1,bias=False)
        nn.init.zeros_(self.strain.weight)
        self.preview=None
        self.capture_contact=False
        self.unworn=False
        self.cut_prior=False

    def unlock(self):
        self.requires_grad_(False)
        self.strain.requires_grad_(True)
        return list(self.strain.parameters())

    def compute(self,table):
        return table[...,:1]+8.*self.strain(table[...,1:])

    def pack(self,base,cue,extra):
        ink=cue[...,:64]
        gain=(ink.square().mean(-1,keepdim=True)/(.24**2)).clamp_max(1.)
        optic=F.linear(F.normalize(ink,dim=-1,eps=.0001),self.axes)
        shape=(optic[...,None]*optic[...,None,:]).flatten(-2)
        if self.unworn:
            extra=extra.clone()
            extra[...,3:5]=0.
            extra[...,17]=0.
            extra[...,19]=0.
        projected=(shape.unsqueeze(-1)*extra.unsqueeze(-2)).flatten(-2)
        baseline=self.switches.bias[:1]
        if self.cut_prior:
            base=baseline.expand_as(base)
        signals=torch.cat(((base-baseline)*.1,projected),-1)
        strength=gain*self.fraction(cue).square()
        return torch.cat((base,strength*signals),-1)

    def contact(self,top,cues):
        cue=cues[...,:FEATURES]
        extra=cues[...,FEATURES:]
        power=super().contact(top,cue)
        table=self.pack(power[...,:1],cue,extra)
        if self.capture_contact:
            self.preview=table
        return torch.cat((self.compute(table),power[...,1:]),-1)

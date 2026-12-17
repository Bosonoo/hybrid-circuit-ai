"""Charge an existing readiness capacitor only over matching visual support.

V2BATCH retina with exactly one multiplicative term added. Keep pulse.py
immutable so the controls can be replayed with their original source.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import batch_pressure
from page import PageEye
from pulse import Pulse,TRACE


class FreshEye(PageEye):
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
        steady=calm*(.75*steady*same+.25)
        trace=torch.stack((down,grip,wear,recovery,steady),1)
        now=torch.cat((v.activity,cue,trace),1)
        # Simple multiplicative contacts. No role or lesson is an input.
        extra=torch.stack((torch.ones_like(down),down,grip,wear,wear.square(),recovery,
                    calm,steady,steady.square(),down*steady,down*calm,grip*steady,
                    slow,near,light,p.optical[:,23],obs.fresh.float(),down*wear,
                    down*recovery,wear*steady),1)
        return p._replace(optical=torch.cat((p.optical,extra),1)),v._replace(activity=now)

class Fresh(Pulse):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=FreshEye()


if __name__=="__main__":
    batch_pressure.fit(batch_pressure.cli(),cls=Fresh,stage="pulse_fresh",
                       extra_sources=("fresh_pressure",))

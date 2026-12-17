"""Frozen composition of the four individually measured changes.

One additional optical feedback path using the existing recent array.
One pulse terminal. No additional actuator, model, scene label or reset.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from actuator import FEATURES
from fresh_pressure import Fresh
import isolate_read
from optical_links import LocalInk
from pulse import Pulse
import settle
from shared_peak import PairedEye


def continuous(p,v,prev):
    # The paired eye already has the calibrated exponent and all three
    # rival contacts. Recompute only the products containing readiness.
    raw=p.optical
    extra=raw[:,32+FEATURES:]
    cue=v.activity[:,6:70]
    same=(-(cue-prev.activity[:,6:70]).square().mean(1)*100000.).exp()
    steady=extra[:,6]*(.75*prev.activity[:,74]*same+.25)
    updated=extra.clone()
    updated[:,7]=steady
    updated[:,8]=steady.square()
    updated[:,9]=extra[:,1]*steady
    updated[:,11]=extra[:,2]*steady
    updated[:,19]=extra[:,3]*steady
    live=v.activity.clone()
    live[:,74]=steady
    return (p._replace(optical=torch.cat((raw[:,:32+FEATURES],updated),1)),
            v._replace(activity=live))


class JoinedEye(PairedEye):
    def sample(self,obs,prev):
        p,v=super().sample(obs,prev)
        return continuous(p,v,prev)


class Joined(LocalInk,Pulse):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=JoinedEye()
        isolate_read.apply(self)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--checkpoint",required=True)
    a.add_argument("--name",required=True)
    opts=a.parse_args()
    settle.freeze(opts.checkpoint,opts.name,cls=Joined,stage="pulse_join",
                  parent=Fresh,title="fresh, exponent 32, chromatic rival, muted read and local ink")

"""V2BW. Apply the existing targets with more weight to timing mistakes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import rehearse
import torch.nn.functional as F


def balanced(net,packet,targets,initial):
    power=net.sequence(packet,initial)[1]
    desired=targets.level
    z=power[...,0]
    ce=F.binary_cross_entropy_with_logits(z,desired,reduction="none")
    def avg(w):
        return (ce*w).sum()/w.sum().clamp_min(1.)
    on,off,edge,forbid=avg(desired),avg(1.-desired),avg(targets.edge),avg(targets.stop)
    idle=F.softplus(power[...,1:]).mean()
    shift=net.core.mix.contact.weight.square().mean()
    original=2.*(.5*on+.5*off+edge)+.5*forbid+idle+.1*shift
    wait=(1.-desired)*(1.-targets.edge)*(1.-targets.stop)
    # Optic channel 12 is tanh(distance/16). Distinguish the last
    # approach from a more distant one in the practice loss only.
    near=(packet.optical[...,12]<.125).float()
    terms=dict(brake=avg(wait*near),approach=avg(wait*(1.-near)),
         maintain=avg((1.-targets.edge)*desired),down=avg(targets.edge*desired),
         up=avg(targets.edge*(1.-desired)))
    cost=original+sum(terms.values())
    return cost,dict(on=on,off=off,edge=edge,forbid=forbid,idle=idle,**terms),z.sigmoid()


if __name__=="__main__":
    rehearse.go(loss=balanced,lr=.003)

"""Supervise short-term pressure conductance on persistent targets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
import linger
from pulse import Pulse
from shade import Shade
import rehearse
from runtime import copy
from sensor import Packet
import surface as ui


def load(item,device,cls):
    old,d=assembly.load(item,"cpu")
    if type(old) is cls:
        return old.to(device),d
    assert type(old) is Shade
    net=cls(old.core.seed)
    v=net.load_state_dict(old.state_dict(),strict=False)
    assert v.missing_keys==["strain.weight"] and not v.unexpected_keys
    net.core.refresh()
    return net.eval().to(device),d


def practice(seed,block,j,n,device):
    idx=7410019+seed+1000*block+10*j
    return ui.make(idx,ui.practice(n,idx+99007),device)


class Bench(linger.Loop):
    def step(self):
        self.net.capture_contact=True
        state,_,y,t=linger.tick(self.net,self.task,self.state,self.roll)
        self.net.capture_contact=False
        copy(self.state,state)
        table=self.net.preview
        self.net.preview=None
        return Packet(table[:,:0],table,table[:,:0]),y,t


def objective(net,packet,t,initial):
    signal=net.compute(packet.optical)[:,0]
    loss=F.binary_cross_entropy_with_logits(signal,t.level,reduction="none")
    def mean(w):
        return (loss*w).sum()/w.sum().clamp_min(1.)
    measures=dict(on=mean(t.level),off=mean(1.-t.level),down=mean(t.edge*t.level),
             up=mean(t.edge*(1.-t.level)),deny=mean(t.stop),
             waiting=mean((1.-t.stop)*(1.-t.level)*(1.-t.edge)),
             keep=mean(t.level*(1.-t.edge)))
    return sum(measures.values()),measures,signal.sigmoid()


def replay(net,p,initial):
    return net.compute(p.optical)[...,0].sigmoid()


def fit(arms,**kwargs):
    args=rehearse.parse(arms)
    if args.verb not in ("train","resume"):
        raise ValueError("Use linger.py for full autonomous evaluation")
    opts=dict(loss=objective,lr=.003,make=practice,decode=linger.panel,check=replay,
                loader=load,loop_cls=Bench)
    opts.update(kwargs)
    rehearse.fit(args,arms[args.arm],**opts)


if __name__=="__main__":
    fit({"pulse":Pulse})

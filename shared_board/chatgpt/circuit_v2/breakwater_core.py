"""BREAKWATER. Keep the original CROSSTOWN forward and backward graph."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from breakwater_rule import ARMS,END,MAX,schedule
from crosstown_core import Course as Original
from crosstown_core import LR,PERIOD,piece,make_inputs,c,w,score,torch
from crosstown_core import create as parent

assert LR==MAX


def create(path,seed,arm,device="cuda"):
    assert arm in ARMS
    return parent(path,seed,"open",device)


def ratio(norm,cap):
    # torch clip_grad_norm_ uses max_norm/(total_norm+1e-6) clamped to 1.
    # The captured graph already applied the cap of one. Preserve its exact
    # gradients until the first scheduled change and adjust the ratio after.
    x=norm+1.e-6
    return (cap/x).clamp_max(1.) / (1./x).clamp_max(1.)


class Course(Original):
    def __init__(self,path,inputs,seed,arm):
        assert arm in ARMS
        super().__init__(path,inputs,seed,"open")
        self.arm=arm
        self.at=0

    def step(self):
        self.at+=1
        cap,eta=schedule(self.arm,self.at)
        self.graph.replay()
        assert all(p.grad is v for p,v in zip(self.part,self.refs,strict=True))
        if cap<1.:
            torch._foreach_mul_(self.refs,ratio(self.stats[1],cap))
        for group in self.opt.param_groups:
            group["lr"]=eta
        self.opt.step()
        return self.stats

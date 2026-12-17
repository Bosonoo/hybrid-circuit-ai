"""R3TURNR. Can the circuit predict that its evidence is about to change?

No teacher at inference. Only the original pulse persists. All branches
share the trained R3TURN joint readout. Compare a direct physical wire
with a small fitted prediction at the very same contact.
"""
from pathlib import Path
import argparse
import sys
import time
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from turn_core import (Turn,Choice,WAIT,TAGS,OUT,TICKS,checksum,beat,think,numeric,record,
                       select,recover,taps)
from ponder_cell import HOME,COST,traces,fingerprint
from ponder_world import FIT,make
from mep_exam import load
from mep_fit import store

CODE="R3TURNR"
LEARNED=("linear","one","shuffle","future")
ARMS=("original","motion",*LEARNED)
RIDGE=1.
# Sum the change at the three visible contacts and the unbound contact,
# then compare its mean magnitude with one tick's original price.
LIMIT=COST


def actual(x):
    return x[...,64:68].sum(-2)


def feature(contact,x,arm):
    # Mean across candidates. Most of the last 20 input channels are
    # shared statistics and have already been repeated four times.
    feats=x[...,64:]
    if arm!="linear":
        feats=contact.cell(feats)
    return F.pad(feats.mean(-2),(0,1),value=1.)


def displacement(net,x,arm,beta):
    if arm=="motion":
        # +4 terminal echo, +2 readout and null, +1 total charge.
        return x[...,0,71,None].expand(*x.shape[:-2],4)
    if arm=="original":
        return torch.zeros_like(actual(x))
    return feature(net.contact,x,arm) @ beta


class Settled(Turn):
    def __init__(self,tag,arm="future"):
        super().__init__(tag,"joint")
        self.arm=arm
        if arm in LEARNED:
            proof=load(OUT/CODE/(tag+"_fit.json"))
            assert checksum(self)==proof["parent"]
            weights=torch.load(HOME/CODE/(tag+".pt"),weights_only=True,map_location="cpu")
            assert fingerprint((weights[arm],))==proof["fits"][arm]["coefficients"]
            self.register_buffer("beta",weights[arm])
        else:
            assert arm in ARMS
            self.beta=None

    def forward(self,state):
        raw=self.output(state)
        x=taps(state,raw)
        vote=self.contact(x)
        move=displacement(self,x,self.arm,self.beta).abs().mean(-1)
        act=vote.choice.argmax(-1)
        # An inhibitory contact can only buy another tick. It never sees
        # the time budget and cannot select an answer or a question.
        action=torch.where(move>LIMIT,WAIT,act)
        col,letters,drawing=[c.argmax(-1) for c in raw]
        return Choice(action,torch.cat((col[:,None],letters,drawing),-1),
                      vote.chance.softmax(-1))


@torch.inference_mode()
def fit(tag):
    start=int(time.time())
    net=Turn(tag)
    parent=checksum(net)
    seed=int(tag[-1])
    w=make(713127+seed,"practice",FIT)
    old=load(OUT/"R3PONDERR"/(tag[0]+"H"+tag[-1]+"_fit.json"))
    assert w.proof()==old["practice"]["input"]
    # No truth, action labels or intervention scores enter the fit.
    # Only the same quiet trajectories used to fit the previous readout.
    current=torch.cat([traces(net,w.take(i,i+64))[0] for i in range(0,FIT,64)],0)
    assert current.shape[:3]==(FIT,7,TICKS)
    here=current[:,:,:-1].flatten(0,2).contiguous()
    later=actual(current[:,:,-1:])-actual(current[:,:,:-1])
    later=later.flatten(0,2)
    one=(actual(current[:,:,1:])-actual(current[:,:,:-1])).flatten(0,2)
    perm=torch.randperm(len(one),generator=torch.Generator().manual_seed(81901+seed))
    result={}
    weights={}
    for arm in LEARNED:
        h=torch.cat([feature(net.contact,x,arm) for x in here.split(1024)],0).double()
        goal={"linear":later,"one":one,"shuffle":later[perm],"future":later}[arm]
        a=h.T @ h + RIDGE*torch.eye(h.shape[1],dtype=torch.float64)
        beta=torch.linalg.solve(a,h.T @ goal.double()).float()
        assert torch.isfinite(beta).all()
        weights[arm]=beta
        result[arm]=dict(coefficients=fingerprint((beta,)),count=beta.numel(),
                         target=fingerprint((goal,)),mean_square=(h @ beta.double()-goal).square().mean().item())
    assert checksum(net)==parent
    folder=HOME/CODE
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(weights,folder/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),dict(tag=tag,started=start,ended=int(time.time()),parent=parent,
         histories=FIT,moments=len(here),practice=w.proof(),signals=fingerprint((current,)),fits=result))
    print(tag,"fitted",len(here),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    for name in p.parse_args().jobs:
        fit(name)

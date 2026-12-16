"""R3SWITCH. Refit the entrance to R3XR from outcomes after intervening.

Inside each R3XR body, route a single event through the same legal
conductances at training and test. No operation labels at deployment.
"""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_rails import Resistant,factory,WIDTH,TOKENS
from overlap import TAGS,HOME,OUT,Packet,think,checksum
from mep_model import spelling

CODE="R3SWITCH"
ARMS=("old","one","all","word","l1","l10","l100")
ONE=("camera","start","mix")
TWO=("forward","reverse","add","add_reverse","hold")
ACTIONS=ONE+TWO
LITERAL=.02
RIDGE=1.


def effects(pair,k):
    # Actuate from raw learned scores or a single training clamp.
    # The same three visual operations and five directed operations are
    # available at every site of the appropriate arity.
    direction=((k==4)|(k==6))[...,None,None]
    edge=torch.where(direction,pair.transpose(-1,-2),pair)
    sense=(k==0).float()
    enter=(k==1).float()+.5*(k==2).float()
    write=((k==3)|(k==4)).float()+.5*((k==5)|(k==6)).float()
    return edge,sense,write,enter


class Switched(Resistant):
    def __init__(self,arm,src):
        torch.nn.Module.__init__(self)
        self.arm=arm
        for name in ("digits","upper","known","front","back"):
            self.register_buffer(name,getattr(src,name).clone())
        # Frozen activation physics and output threshold, no old input votes.
        self.rate,self.power,self.threshold=src.rate,src.power,src.threshold
        # A signed readout can drive each of eight mutually exclusive effects.
        size=4*(len(src.known)-1)+TOKENS*WIDTH*6
        self.register_buffer("slope",self.rate.new_zeros(size,len(ACTIONS)))

    def currents(self,x):
        count,pair,region=self.fields(x)
        packed=(x*self.digits).sum(-1)
        row=torch.searchsorted(self.known,packed)
        hit=(self.known[row]==packed)
        # Static number of terminals, so there is no reduction over a batch
        # and no test-dependence of vocabulary size or lexical current.
        col=torch.arange(len(self.known)-1,device=x.device)
        known=(row[...,None]==col)&hit[...,None]
        regional=(region.float() @ known.float()).flatten(-2)
        # The two possible names have their own raw input via R3XR terminals.
        # Preserve all ordered modifier characters, including unknown words.
        mod=x*region[...,-1,:,None]
        literal=spelling(mod).flatten(-2)*(0. if self.arm=="word" else LITERAL)
        return count,pair,torch.cat((regional,literal),-1)

    def choose(self,x):
        n,edge,features=self.currents(x)
        score=features @ self.slope
        a=score[...,:3].argmax(-1)
        b=3+score[...,3:].argmax(-1)
        k=torch.where(n==1,a,torch.where(n==2,b,7))
        return edge,k,score

    def forward(self,x):
        edge,k,_=self.choose(x)
        return effects(edge,k)


def replace(model,arm):
    model.control=Switched(arm,model.control)
    return model.eval().requires_grad_(False)


def make(tag,arm,dev="cpu"):
    net=factory(tag,dev)
    if arm=="old":
        return net
    net=replace(net,arm)
    from mep_exam import load
    v=load(OUT/CODE/(tag+"_fit.json"))["fits"][arm]
    w=torch.load(HOME/CODE/(tag+"_"+arm+".pt"),weights_only=True,map_location=dev)
    net.control.slope.copy_(w)
    assert checksum(net.control)==v["model"]
    return net


def force(net,st,card,k):
    # Training only, override the four drives at exactly one moment.
    def clamp(module,items,original):
        _,pair,_=module.fields(items[0])
        assert tuple(pair.shape[:2])==(len(card.tail),1)
        return effects(pair,k[:,None])
    token=net.control.register_forward_hook(clamp)
    try:
        return net.observe(card,st)
    finally:
        token.remove()

"""R3XR. Separate latency, admission and the amplitude of a link."""
import argparse
from pathlib import Path
import sys

import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap import (WIDTH,TOKENS,ListenerX,words,render,Unit,BANDS,create)
from overlap_train import fit,smoke,settings
from overlap_world import prepare

CODE="R3XR"
WIDTHS={"C":60,"G":42}


def inventory():
    labels=words()
    letters=torch.tensor([render(x)[1][0].tolist() for x in labels])
    digits=32**torch.arange(WIDTH)
    known=(letters*digits).sum(-1).sort().values
    assert known.min()>0 and known.unique().numel()==len(known)
    triples=letters[(letters!=0).sum(1)==3]
    front=torch.bincount(triples[:,0]*32+triples[:,1],minlength=1024)>=4
    back=torch.bincount(triples[:,2],minlength=32)>=4
    return dict(known=torch.cat([known,torch.tensor([2**61])]),digits=digits,front=front,back=back)


class Resistant(ListenerX):
    def __init__(self,family):
        nn.Module.__init__(self)
        for k,v in inventory().items():
            self.register_buffer(k,v)
        self.register_buffer("upper",torch.ones(TOKENS,TOKENS,dtype=torch.bool).triu(1))
        w=WIDTHS[family]
        self.words=nn.Embedding(len(self.known),BANDS,padding_idx=0)
        self.combine=Unit(family,4*BANDS,w)
        self.out=nn.Linear(w,8)
        self.strength=nn.Parameter(torch.zeros(2))
        self.rate=nn.Parameter(torch.tensor(3.))
        self.power=nn.Parameter(torch.tensor(-.65))
        self.threshold=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,1))
        with torch.no_grad():
            self.words.weight.mul_(.35)
            self.out.bias.copy_(torch.tensor([.7,0.,-.25,0.,.4,-.25,0.,.4]))
            self.threshold[-1].bias.fill_(.5)

    def candidates(self,x):
        a=self.front[x[...,0]*32+x[...,1]]
        b=self.back[x[...,2]]
        return a & b & x[...,3].eq(0)

    def fields(self,x):
        match=self.candidates(x)
        n=match.long().sum(-1)
        pair=match[...,None,:] & match[...,None] & self.upper & n.eq(2)[...,None,None]
        valid=(x[...,0]!=0) & ~match
        prior=match.long().cumsum(-1)
        before=(prior==0)&valid
        middle=(prior==1)&valid
        after=(prior==2)&valid
        bands=torch.stack((before,middle,after,valid),-2)
        return n,pair.float(),bands

    def forward(self,x):
        n,p,mask=self.fields(x)
        drive=(mask.float() @ self.exposure(x)).tanh()
        z=2.*self.out(self.combine(drive.flatten(-2)))
        sense,side=z[...,:2].sigmoid().unbind(-1)
        q=z[...,2:].unflatten(-1,(2,3)).softmax(-1)
        level=q[...,2]+q[...,1]*self.strength.sigmoid()
        write,pulse=level.unbind(-1)
        edge=torch.lerp(p.transpose(-1,-2),p,side[...,None,None])
        return edge,sense*n.eq(1),write*n.eq(2),pulse*n.eq(1)


def factory(tag,device,train=False):
    return create(tag,device,train,code=CODE,controller=Resistant)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["fit","smoke"])
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    op=cli.parse_args()
    settings()
    if op.action=="smoke":
        smoke(op.device,factory,prepare,Resistant)
    else:
        for tag in op.jobs:
            fit(tag,op.device,code=CODE,factory=factory)

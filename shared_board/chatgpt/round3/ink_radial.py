"""R3OR. Pressure switches between approach and competing radial contacts."""
import argparse
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_hand import TAGS,Stylus,Unit,PATCH,STEPS
from ink_world import KINDS,practice
from ink_fit import number,frames,fit
from ink_test import run

CODE="R3OR"
OLD="R3OF"
SALTS=(806153,915383)


class Radial(Stylus):
    def __init__(self,family):
        nn.Module.__init__(self)
        ref=Stylus(family)
        for item in ("delta","grid","steps"):
            self.register_buffer(item,getattr(ref,item))
        outside=torch.arange(49)
        j=outside[outside!=24]
        d=self.delta[j].float()
        r=d.norm(dim=-1,keepdim=True)
        self.register_buffer("pos",j)
        self.register_buffer("direction",d/r)
        self.register_buffer("radius",torch.cat((r/5.,r.square()/18.,d.abs().sum(-1,True)/6.),1))
        route=(d.sign()[:,None]==self.steps[:8]).all(-1)
        assert route.sum(1).eq(1).all()
        self.register_buffer("route",route)
        a,b=(39,52) if family=="C" else (15,17)
        self.approach=nn.Sequential(Unit(family,5,a),nn.Linear(a,10))
        self.contact=nn.Sequential(Unit(family,7,b),nn.Linear(b,1))
        self.release=nn.Parameter(torch.zeros(1))

    def forward(self,x):
        n=x.shape[0]
        v=x[:,3*PATCH:]
        up=self.approach(v[:,3:])
        rgb=x[:,:3*PATCH].reshape(n,3,PATCH).index_select(2,self.pos).transpose(1,2)
        along=F.normalize(v[:,:2],dim=-1) @ self.direction.T
        local=torch.cat([rgb,self.radius.expand(n,-1,-1),along[...,None]],-1)
        # Each candidate excites its octant. Summation in log space.
        # Release can defeat all eight. There is no answer rule for
        # the nearest unvisited pixel or for the end of the path.
        z=self.contact(local)
        drive=torch.logsumexp(z.masked_fill(~self.route[None],-1.e4),1)
        down=torch.cat((drive,drive.new_full((n,1),-1.e4),self.release.expand(n,1)),1)
        return torch.where(v[:,2:3].bool(),down,up)


def course(net,world,seed):
    x,y=frames(net,world,seed)
    gen=torch.Generator().manual_seed(520241+seed)
    n=0
    for row in x.split(8192,0):
        ink,own,err=row[:,:3*PATCH].view(len(row),3,PATCH).unbind(1)
        level=.69+.31*torch.rand(ink.shape,generator=gen)
        dim=.22*torch.rand(ink.shape,generator=gen)
        ink.copy_(torch.where(ink>0,ink*level,dim))
        err.copy_(ink-own)
        n+=len(row)
    assert n==len(y)
    return x,y


def smoke(dev):
    data=practice(2,48)
    torch.manual_seed(410771)
    pairs=[]
    for family in "CG":
        net=Radial(family)
        assert number(net)==2495
        x,y=course(net,data,2)
        pairs.append((x,y))
        assert x.abs().max()<=1.0001
        net=net.to(dev)
        logits=net(x.to(dev))
        loss=F.cross_entropy(logits,y.to(dev))
        assert loss<100
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert all(torch.equal(a,b) for a,b in zip(*pairs,strict=True))
    print("pressure switch and contact derivatives checked",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    cli.add_argument("--ref",action="store_true")
    op=cli.parse_args()
    torch.set_num_threads(1)
    if not op.ref:
        smoke(op.device)
    for tag in op.jobs:
        if op.ref:
            from ink_fit import load,modelsum,OUT,save
            from ink_test import held,move
            import time
            net=load(tag,op.device)
            panels={}
            start=int(time.time())
            for s in SALTS:
                for mode in KINDS:
                    w=held(s,mode)
                    for kind in (("open","exchange","forget") if mode=="open" else (mode,)):
                        panels[f"{s}_{kind}"]=dict(proof=w.key(),actions=move(net,w.to(op.device),kind,op.device))
            save(OUT/OLD/(tag+"_test.json"),dict(tag=tag,checksum=modelsum(net),panels=panels,
                 started=start,ended=int(time.time())))
            print("replayed",tag,len(panels),flush=True)
        else:
            fit(tag,op.device,Radial,CODE,course)
            run(tag,op.device,Radial,CODE,salts=SALTS)

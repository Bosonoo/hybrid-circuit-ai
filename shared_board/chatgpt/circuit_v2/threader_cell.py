"""THREADER. The active subject is 64 real currents, part of one live state."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
from loom_cell import ADDR,FEATURE
from threader_cases import ARMS
from upbeat_cell import POWER,LINKS

WIDTH={"rc":48,"gru":38}
MIX=40


def size(k):
    h=WIDTH[k]
    one=2*h*(FEATURE+h+1)if k=="rc"else 3*h*(FEATURE+h+2)
    return 2*one+(4*h+1)*MIX+(2*h+1)*6+MIX+1


PARAMETERS={a:size(a)for a in ARMS}
assert abs(PARAMETERS["rc"]-PARAMETERS["gru"])<=.05*PARAMETERS["rc"]


class Sweep(nn.Module):
    def __init__(self,k):
        super().__init__()
        h=WIDTH[k]
        self.k=k
        self.h=h
        if k=="rc":
            self.drive=nn.Linear(FEATURE,h*2)
            self.previous=nn.Linear(h,h*2,bias=False)
        else:self.gru=nn.GRU(FEATURE,h,batch_first=True)

    def forward(self,x):
        if self.k=="gru":return self.gru(x)[0]
        v=x.new_zeros(len(x),self.h)
        series=[]
        for d in self.drive(x).unbind(1):
            leak,target=(d+self.previous(v)).chunk(2,dim=-1)
            v=v+(-leak).sigmoid()*(target.tanh()-v)
            series.append(v)
        return torch.stack(series,1)


class Gate(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.kind=k
        self.units=WIDTH[k]*2
        self.left=Sweep(k)
        self.right=Sweep(k)
        self.command=nn.Linear(self.units,6)
        self.site=nn.Linear(self.units,MIX)
        self.bias=nn.Linear(self.units,MIX,bias=False)
        self.pointer=nn.Linear(MIX,1)
        for module in (self.command,self.pointer):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        self.register_buffer("line",torch.eye(17)[list(LINKS)],persistent=False)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]

    def forward(self,x,valid):
        assert x.shape[:2]==valid.shape and x.size(2)==FEATURE
        n,t,_=x.shape
        length=valid.sum(1)
        loc=torch.arange(t,device=x.device)
        rev=(length[:,None]-loc-1).clamp_min(0)
        def reverse(v):
            return v.gather(1,rev[:,:,None].expand(-1,-1,v.size(-1)))
        a,b=self.left(x),self.right(reverse(x))
        full=torch.cat((a,b),-1)
        last=full.gather(1,(length-1)[:,None,None].expand(n,1,self.units)).squeeze(1)
        features=torch.cat((a,reverse(b)),-1)
        units=(self.site(features)+self.bias(last)[:,None,:]).tanh()
        words=self.pointer(units).squeeze(-1).masked_fill(~valid,-1.e4)
        drives=self.command(last)
        return drives[:,:5],torch.cat((drives[:,5:],words),1)

    def current(self,seen,addr,q,prior):
        # No string, target type, fresh/held role, earlier reply or hand rule enters.
        logits,sites=self(seen[0],seen[2])
        p=logits.softmax(1)
        sq=p.square()
        signal=POWER*((sq[:,1:]-sq[:,:1]).clamp_min(0.)@self.line)
        # Include one earlier focus on the same footing as each new location.
        a=torch.cat((prior[:,None],addr),1)
        y=sites.softmax(1)
        goal=F.normalize((y[:,None]@a).squeeze(1),dim=-1,eps=1.e-5)
        coupling=(p[:,2:].amax(1,True)-p[:,:2].amax(1,True)).clamp_min(0.)
        # Both values are convex mixtures. Unit-norm endpoints bound their norms.
        chosen=q+coupling*(goal-q)
        following=prior+coupling*(goal-prior)
        return chosen,following,signal,(p,y,coupling)


def contact(floor,layer,memory,seen,prior):
    """Adapt the ordinary BROCADE contact to a continuous learned subject."""
    from brocade_cell import m,WIDTH as PIECES,CHOICES
    addr,prob,q,route=floor.activity(seen)
    pending=prob@seen[1]-(addr@memory)*prob.sum(-1,keepdim=True)
    after=(memory+addr.transpose(1,2)@pending).clamp(-1.,1.)
    if layer is None:
        query,subject,prime,marks=q,prior,None,None
    else:
        query,subject,prime,marks=layer.current(seen,addr,q,prior)
    mode=route+floor.evidence(memory,query,route)
    _,two=floor.return_signal(memory,query,mode)
    score=(addr@query.unsqueeze(-1)).squeeze(-1)*12.
    focus=score.masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,m.ADDR:]).view(len(memory),1,m.COUNT,m.BITS)
    traces=torch.cat((item,two),1)[:,:,:PIECES].reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    return after,(signals,mode),(prob,focus,query),subject,prime,marks


def check():
    torch.manual_seed(775849)
    torch.set_num_threads(1)
    rows,t=12,19
    x=torch.randn(rows,t,FEATURE)
    length=(torch.arange(rows)*7%t)+1
    v=torch.arange(t)[None]<length[:,None]
    addr=F.normalize(torch.randn(rows,t,ADDR),dim=-1)
    q,pr=[F.normalize(torch.randn(rows,ADDR),dim=-1)for _ in range(2)]
    for arm in ARMS:
        layer=Gate(arm)
        sent,future,first,(_,_,alpha)=layer.current((x,None,v),addr,q,pr)
        assert torch.equal(q,sent)and torch.equal(future,pr)and not first.any()and not alpha.any()
        opt=torch.optim.Adam(layer.parameters(),lr=.004)
        for j in range(4):
            a,b=layer(x,v)
            loss=F.cross_entropy(a,torch.arange(rows)%5)+F.cross_entropy(b,length)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert layer.pointer.weight.grad.norm()>0 and layer.command.weight.grad.norm()>0
            for branch in (layer.left,layer.right):
                assert bool(sum(p.grad.norm() for p in branch.parameters()))==bool(j)
            opt.step()
        mask=x.clone()
        mask[~v]=42.
        assert all(torch.equal(a,b)for a,b in zip(layer(x,v),layer(mask,v)))
        after,subject,prime,(d,e,h)=layer.current((x,None,v),addr,q,pr)
        assert all(torch.isfinite(z).all()for z in (after,subject,prime,d,e,h))
        assert prime.abs().max()<=22 and e[:,1:][~v].sum()==0
        assert after.norm(dim=-1).max()<=1.00001 and subject.norm(dim=-1).max()<=1.00001
        assert (after-q).abs().max()>0 and (subject-pr).abs().max()>0
        # The contents of an unrelated numeric bank cannot change this layer.
        y=layer.current((x,torch.randn_like(x),v),addr,q,pr)
        assert all(torch.equal(s,t)for s,t in zip((after,subject,prime),y[:3]))
        print(arm,PARAMETERS[arm],layer.units,"neutral, bounded, both gradients, padding and target isolation")


if __name__=="__main__":check()

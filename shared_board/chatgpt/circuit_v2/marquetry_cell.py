"""MARQUETRY. A local return path to the action current in one word competition."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
from loom_cell import ADDR,FEATURE as WORD
from marquetry_cases import ARMS
from latchkey_cell import resonance,offset,enhance
FEATURE=WORD+1
from upbeat_cell import POWER,LINKS

WIDTH={"mean":48,"return":48,"gru":38}
MIX=40


def size(k):
    h=WIDTH[k]
    one=2*h*(FEATURE+h+1)if k!="gru"else 3*h*(FEATURE+h+2)
    return 2*one+(4*h+1)*MIX+(2*h+1)*6+MIX+1+2*h*5


PARAMETERS={a:size(a)for a in ARMS}
assert abs(PARAMETERS["return"]-PARAMETERS["gru"])<=.05*PARAMETERS["return"]


class Sweep(nn.Module):
    def __init__(self,k):
        super().__init__()
        h=WIDTH[k]
        self.k=k
        self.h=h
        if k!="gru":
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
        self.detail=nn.Linear(self.units,5,bias=False)
        for module in (self.command,self.pointer):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.detail.weight)
        self.register_buffer("line",torch.eye(17)[list(LINKS)],persistent=False)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]

    def forward(self,x,valid,broadcast=False):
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
        sites=torch.cat((drives[:,5:],words),1)
        scores=enhance(sites,16.*x[:,:,-1],valid)
        local=scores.softmax(1)[:,1:]
        # Same total mass, equal compute and same local states in both arms.
        average=local.sum(1,True)*valid/length[:,None]
        selective=not broadcast and self.kind!="mean"
        weight=local if selective else average
        chosen=(weight[:,None]@features).squeeze(1)
        action=drives[:,:5]+self.detail(chosen)
        return action,scores


def observe(seen,addr,memory):
    return torch.cat((seen[0],(offset(resonance(addr,memory))/16.)[:,:,None]),2)


def current(self,seen,addr,q,prior,memory,broadcast=False):
    # No string, target type, fresh/held role, earlier reply or hand rule enters.
    logits,sites=self(observe(seen,addr,memory),seen[2],broadcast)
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


def contact(floor,layer,memory,seen,prior,broadcast=False):
    """Same deposit and subject. Change how the five action logits receive local information."""
    from brocade_cell import m,WIDTH as PIECES,CHOICES
    addr,prob,q,route=floor.activity(seen)
    pending=prob@seen[1]-(addr@memory)*prob.sum(-1,keepdim=True)
    after=(memory+addr.transpose(1,2)@pending).clamp(-1.,1.)
    if layer is None:
        query,subject,prime,marks=q,prior,None,None
    else:
        query,subject,prime,marks=current(layer,seen,addr,q,prior,memory,broadcast)
    mode=route+floor.evidence(memory,query,route)
    _,two=floor.return_signal(memory,query,mode)
    score=(addr@query.unsqueeze(-1)).squeeze(-1)*12.
    focus=score.masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,m.ADDR:]).view(len(memory),1,m.COUNT,m.BITS)
    traces=torch.cat((item,two),1)[:,:,:PIECES].reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    return after,(signals,mode),(prob,focus,query),subject,prime,marks




def check():
    torch.manual_seed(67393)
    torch.set_num_threads(1)
    mock=torch.randn(8,17,FEATURE)
    mock[:,:,-1]=torch.rand_like(mock[:,:,0])
    valid=torch.arange(17)[None,:]<torch.arange(6,14)[:,None]
    start=torch.random.get_rng_state()
    for k in ARMS:
        torch.random.set_rng_state(start)
        layer=Gate(k)
        cap=PARAMETERS[k]
        y,z=layer(mock,valid)
        assert y.count_nonzero()==0 and torch.isfinite(z).all()
        x=mock.clone()
        x[~valid]=-100.
        assert all(torch.equal(p,q)for p,q in zip((y,z),layer(x,valid)))
        label=torch.arange(8)%5
        pick=1+torch.arange(8)%5
        opt=torch.optim.Adam(layer.parameters(),lr=.004,foreach=False)
        for j in range(2):
            opt.zero_grad(set_to_none=True)
            y,z=layer(mock,valid)
            loss=F.cross_entropy(y,label)+F.cross_entropy(z,pick)
            loss.backward()
            assert layer.detail.weight.grad.abs().sum()>0
            if j:assert layer.left(mock).isfinite().all()and layer.site.weight.grad.abs().sum()>0
            if j==0 and k=="mean":
                original=tuple(p.detach().clone()for p in layer.parameters())
            if j==0 and k=="return":
                assert all(torch.equal(a,b)for a,b in zip(original,layer.parameters(),strict=True))
            opt.step()
        a,b=layer(mock,valid)
        c,d=layer(mock,valid,True)
        assert torch.equal(b,d)and torch.equal(a,c)==(k=="mean")
        assert b.softmax(1)[:,1:][~valid].sum()==0
        print("MARQUETRY",k,cap,"padding, neutral, gradient, broadcast control")


if __name__=="__main__":check()

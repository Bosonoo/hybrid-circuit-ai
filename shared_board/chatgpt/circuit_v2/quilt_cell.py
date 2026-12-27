"""QUILT. A single request encoder, address, subject and answer competition."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
from loom_cell import ADDR,FEATURE as WORD
from quilt_cases import ARMS,CONTROL
import archway_cell as route
from brocade_cell import m,WIDTH as PIECES,CHOICES
from bookcloth_cell import ADDED,empty
from latchkey_cell import resonance,offset,enhance
FEATURE=WORD+1
from upbeat_cell import POWER,LINKS

WIDTH={"mean":48,"rc":48,"gru":38}
MIX=40


def size(k):
    h=WIDTH[k]
    one=2*h*(FEATURE+h+1)if k!="gru"else 3*h*(FEATURE+h+2)
    return 2*one+(4*h+1)*MIX+(2*h+1)*9+MIX+1+2*h*8+(route.DIM+1)*12+13


PARAMETERS={a:size(a)for a in ARMS}
assert abs(PARAMETERS["rc"]-PARAMETERS["gru"])<=.05*PARAMETERS["rc"]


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
        self.command=nn.Linear(self.units,9)
        self.site=nn.Linear(self.units,MIX)
        self.bias=nn.Linear(self.units,MIX,bias=False)
        self.pointer=nn.Linear(MIX,1)
        self.detail=nn.Linear(self.units,8,bias=False)
        self.echo=nn.Sequential(nn.Linear(route.DIM,12),nn.Tanh(),nn.Linear(12,1))
        for module in (self.command,self.pointer,self.echo[2]):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.detail.weight)
        self.register_buffer("line",torch.eye(17)[list(LINKS)],persistent=False)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]

    def quality(self,x):return self.echo(x).squeeze(-1)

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
        sites=torch.cat((drives[:,8:],words),1)
        scores=enhance(sites,16.*x[:,:,-1],valid)
        local=scores.softmax(1)[:,1:]
        # Same total mass, equal compute and same local states in both arms.
        average=local.sum(1,True)*valid/length[:,None]
        selective=not broadcast and self.kind!="mean"
        weight=local if selective else average
        chosen=(weight[:,None]@features).squeeze(1)
        action=drives[:,:8]+self.detail(chosen)
        return action,scores


def observe(seen,addr,memory):
    return torch.cat((seen[0],(offset(resonance(addr,memory))/16.)[:,:,None]),2)


def contact(floor,layer,memory,seen,prior,method="learn",check=False):
    """Read the current words once. Changes made on this turn are only available next turn."""
    assert method in CONTROL
    addr,prob,q,route0=floor.activity(seen)
    logits,sites=layer(observe(seen,addr,memory),seen[2],method=="cut")
    p=logits.softmax(1)
    intent=p.argmax(1)
    old,word=prior.split((ADDR,ADDED),1)
    search=torch.cat((old[:,None],addr),1)
    goal=route.address(search,sites)
    y=sites.softmax(1)
    values=torch.cat((word[:,None],seen[1][:,:,ADDR:ADDR+ADDED]),1)
    live=(y[:,None]@values).squeeze(1)
    # Confidence controls how much of the previous subject survives a change.
    active=(p[:,2:7].amax(1,True)-p[:,(0,1,7)].amax(1,True)).clamp_min(0.)
    routekey=q+active*(goal-q)
    trace=route.chain(memory,routekey)
    quality=layer.quality(route.features(trace))
    high=quality>0.
    if method=="fixed":high=trace[:,:,:ADDR].square().mean(-1).sqrt()>=.55
    depth=high.long().cumprod(1).sum(1)
    walk=intent.eq(5)
    cost=(depth+1).clamp_max(route.N)
    if method in ("one","two"):
        cost=torch.full_like(depth,1 if method=="one"else 2)
        depth=cost*high[:,0]
    # Absent or prematurely ending paths cannot license a spoken fact.
    needs=intent.ge(3)&intent.le(5)
    expect=torch.where(intent.eq(4),2,1)
    count=torch.where(walk,depth,needs*expect)
    present=torch.where(walk,depth>0,high[:,0]&(~intent.eq(4)|high[:,1]))
    no=(needs&~present)
    spent=torch.where(walk,cost,needs*expect)
    decided=torch.where(no,1,intent)
    chosen=active*(~no[:,None])
    nxt=prior+chosen*(torch.cat((goal,live),1)-prior)
    mode=route0+floor.evidence(memory,routekey,route0)
    _,two=floor.return_signal(memory,routekey,mode)
    far=route.select(trace,count)[:,ADDR:].reshape(-1,m.COUNT,m.BITS)
    two=torch.stack((two[:,0],torch.where(walk[:,None,None],far,two[:,1])),1)
    focus=((addr@routekey.unsqueeze(-1)).squeeze(-1)*12.).masked_fill(~seen[2],-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,ADDR:ADDR+ADDED]).squeeze(1)
    item=(item+active*(live-item)).view(-1,PIECES,m.BITS)
    traces=torch.cat((item[:,None],two[:,:,:PIECES]),1).reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    # Use the inherited end, subject, immediate and second spelling contacts.
    ready=torch.stack((decided.eq(1)|decided.eq(7),decided.eq(2),decided.eq(3),
                       decided.eq(4)|decided.eq(5)),dim=1)
    prime=POWER*(p.amax(1,True).square()-p[:,:1].square()).clamp_min(0.)*(ready.float()@layer.line)
    after=route.write(memory,addr,prob,seen[1])
    if method!="open":after=torch.where(intent.eq(7)[:,None,None],after,memory)
    if check:
        assert torch.isfinite(signals).all()and prime.isfinite().all()
        assert after.abs().max()<=1. and nxt[:,ADDR:].abs().max()<=1.00001
        assert nxt[:,:ADDR].norm(dim=1).max()<=1.0001
        assert not prime[decided.eq(0)|decided.eq(6)].any()
        assert torch.equal(prior[chosen[:,0]==0.],nxt[chosen[:,0]==0.])
    info=dict(intent=intent,action=decided,site=sites.argmax(1),hops=count*present,work=spent,
              quality=quality,logits=logits)
    return after,(signals,mode),(prob,focus,routekey),nxt,prime,(p,y,chosen),info

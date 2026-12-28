"""YARDARM. A local conditioning current inside a frozen Register writer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_cell import nn,FEATURE,BOUND
from ballotbox_cell import views
from upstage_cell import torch,measure,level,SIZE
from yardarm_cases import TEST

H=48
DIM=FEATURE+96
PARAMS=(DIM+1)*H+(2*H+1)*3
assert PARAMS==6819


def observe(sweep,words,valid):
    shared,_=views(sweep.layer,words,valid)
    return torch.cat((words,shared[0]),dim=2),valid


class Style(nn.Module):
    def __init__(self):
        super().__init__()
        self.receive=nn.Linear(DIM,H)
        self.preference=nn.Linear(2*H,3)
        nn.init.zeros_(self.preference.weight)
        nn.init.zeros_(self.preference.bias)
        t=torch.arange(BOUND)
        diff=t[:,None]-t[None,:]
        self.register_buffer("lag",(diff>0)*(.25*.75**(diff-1).clamp_min(0)),persistent=False)
        assert sum(v.numel()for v in self.parameters())==PARAMS

    def forward(self,x,valid,cut=False):
        live=valid.unsqueeze(2)
        count=valid.sum(1,True)
        a=self.receive(x).tanh()*live
        lag=self.lag[:a.size(1),:a.size(1)]
        left,right=a.chunk(2,dim=2)
        dep=torch.cat((lag@left,lag.T@right),dim=2)
        z=a+(0. if cut else 2.)*dep*a.roll(H//2,2)
        avg=z.sum(1)/count
        peak=z.masked_fill(~live,-1.e4).amax(1)
        return self.preference(torch.cat((avg,peak),1))


def strength(arm,r,p):
    assert arm in TEST
    s,n=(2.*p[:,1:]-1.).clamp(0.,1.).unbind(1)
    if arm=="off":return r*0.
    if arm=="max":return 1.-r
    if arm=="forward":return s*(1.-r)
    return s*(1.-r)-n*r


def apply(state,axis,arm,p):
    """Return a new state, with only its pre-contact layer voltages possibly changed."""
    v=measure(state)
    r=level(v,axis)
    w=strength(arm,r,p)
    assert p.shape==(v.shape[0],3)and w.abs().max()<=1.
    d=axis[0]
    if arm=="turned":d=d.view(12,640).roll(307,1).flatten()
    raw=v+w[:,None]*d
    now=torch.where(w[:,None]!=0,raw.clamp(-1.,1.),v)
    layer=state[0].clone()
    layer[:,:2*SIZE].view(-1,12,2,640)[:,:,0]=now.view(-1,12,640)
    after=layer,*state[1:]
    data=torch.cat((p,r[:,None],w[:,None],(now-v).norm(dim=1)[:,None],
                   (raw.abs()>1.).sum(1,True)),dim=1)
    assert torch.equal(measure(after),now)
    return after,data

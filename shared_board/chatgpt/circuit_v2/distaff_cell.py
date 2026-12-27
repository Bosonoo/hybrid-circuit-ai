"""DISTAFF. An additional input to the same last voltage layer.

No vocabulary class, incident list, timing rule, answer or teacher in these
contacts. The live code processes only the current ordinary sensory fields.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from loom_cell import FEATURE,ADDR

GOAL=96
PATH=128
SENSORY=25826
NEW=61440
ARMS=("pulse","held")


def features(seen):
    words,values,active=seen
    assert words.shape[-1]==FEATURE and values.shape[:2]==active.shape==words.shape[:2]
    return torch.cat((words,values[:,:,:ADDR]),-1),active


class Purpose(nn.Module):
    """One shared projection per active position of the current line."""
    def __init__(self):
        super().__init__()
        self.response=nn.Linear(FEATURE+ADDR,PATH)
        self.gain=nn.Linear(PATH,1)
        self.collect=nn.Linear(PATH,GOAL,bias=False)
        self.level=nn.Linear(GOAL,1)
        assert sum(p.numel()for p in self.parameters())==SENSORY

    def forward(self,light,active):
        strength=self.response(light).tanh()
        gate=self.gain(strength).sigmoid()
        voltage=self.collect(strength*gate).masked_fill(~active[:,:,None],0.)
        purpose=(voltage.sum(1)/active.sum(1,True).float().clamp_min(1.).sqrt()).tanh()
        return purpose,self.level(purpose)


class Contribute(nn.Module):
    def __init__(self):
        super().__init__()
        self.feed=nn.Linear(GOAL,640,bias=False)
        nn.init.zeros_(self.feed.weight)
        assert sum(p.numel()for p in self.parameters())==NEW

    def forward(self,signal,level):
        return self.feed(signal).tanh()*level.sigmoid()


class Blend(nn.Module):
    """Two summed currents, fixed before emitting an answer."""
    def __init__(self,inlet,purpose,contribute):
        super().__init__()
        self.object=inlet
        self.purpose=purpose
        self.more=contribute

    def fields(self,sig,seen,arm):
        prior=self.object(sig,seen,arm)
        state,level=self.purpose(*features(seen))
        further=self.more(state,level)
        return prior,(prior+further).clamp(-1.,1.),state,level

    def forward(self,sig,seen,arm):
        return self.fields(sig,seen,arm)[1]


def current(tokens,initial,combined,arm,emit):
    assert arm in ARMS
    full,allowed,index=emit(tokens,combined)
    prior,_,_=emit(tokens,initial)
    return (full if arm=="held"else torch.where(tokens.eq(2).unsqueeze(-1),full,prior)),allowed,index


def check():
    import bobbin_cell as u
    torch.manual_seed(48617)
    base=Purpose().eval().requires_grad_(False)
    x=torch.randn(7,19,FEATURE+ADDR)
    mask=torch.arange(19)[None]<torch.arange(8,15)[:,None]
    a,b=base(x,mask)
    blank=x.clone()
    blank[~mask]=300.
    s,t=base(blank,mask)
    assert torch.equal(a,s)and torch.equal(b,t)
    assert a.abs().max()<=1.
    project=Contribute()
    q=project(a,b)
    assert torch.count_nonzero(q)==0
    q.square().sum().add(q.sum()).backward()
    assert project.feed.weight.grad.abs().sum()>0
    obj=torch.randn(7,5,640).tanh()
    both=(obj+.3).clamp(-1.,1.)
    tokens=torch.tensor([[0,1,10,3,2,9,10,3,1,11,3,2,14,3,0]]*7)
    p,y,starts=current(tokens,obj,both,"pulse",u.emit)
    h,v,index=current(tokens,obj,both,"held",u.emit)
    assert torch.equal(v,y)and torch.equal(index,starts)and (h[~v]==0).all()
    old=u.emit(tokens,obj)[0]
    assert torch.equal(p[tokens==2],h[tokens==2])and torch.equal(p[tokens!=2],old[tokens!=2])
    assert torch.equal(h[:,4],both[:,0])and torch.equal(h[:,6],both[:,0])
    assert torch.equal(h[:,11],both[:,1])and torch.equal(h[:,12],both[:,1])
    assert torch.equal(p[:,12],obj[:,1])
    changed=both.clone()
    changed[:,1:]=0.
    for arm in ARMS:
        w=current(tokens,obj,changed,arm,u.emit)[0]
        assert torch.equal(w[:,:11],current(tokens,obj,both,arm,u.emit)[0][:,:11])
    print("DISTAFF feature mask, neutral start, gradient, both durations and no look-ahead passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()

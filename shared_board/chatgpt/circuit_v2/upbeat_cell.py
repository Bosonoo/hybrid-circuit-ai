"""UPBEAT. Transient activation of four pre-existing first-piece contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from torch.nn import functional as F
from upbeat_cases import ARMS,WIDTH

POWER=22.
LINKS=(1,2,7,12)
PARAMETERS={"order":12741,"sorted":12741,"gru":12855}


def canonical(x,valid):
    # Stable lexicographic sort, identical words tie harmlessly. Sort *accessed*
    # contacts only. Invalid positions are always a suffix.
    assert x.shape[-1]==WIDTH and valid.shape==x.shape[:2]
    n,t=x.shape[:2]
    ix=torch.arange(t,device=x.device).expand(n,t)
    for k in reversed(range(WIDTH)):
        val=x[:,:,k].gather(1,ix)
        ix=ix.gather(1,torch.argsort(val,dim=1,stable=True))
    ix=ix.gather(1,torch.argsort((~valid).long().gather(1,ix),dim=1,stable=True))
    return x.gather(1,ix[...,None].expand_as(x))


class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.units=50 if arm=="gru"else 64
        if arm=="gru":self.step=nn.GRU(WIDTH,self.units,batch_first=True)
        else:
            self.sensory=nn.Linear(WIDTH,2*self.units)
            self.feedback=nn.Linear(self.units,2*self.units,bias=False)
        self.readout=nn.Linear(self.units,5)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer("line",torch.eye(17)[list(LINKS)],persistent=False)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[arm]

    def forward(self,x,valid):
        light=x[:,:,:WIDTH].contiguous()
        if self.arm=="sorted":light=canonical(light,valid)
        if self.arm=="gru":
            h=self.step(light)[0]
            index=(valid.sum(1)-1)[:,None,None].expand(-1,1,self.units)
            state=h.gather(1,index).squeeze(1)
        else:
            state=light.new_zeros(len(x),self.units)
            drive=self.sensory(light)
            for u,v in zip(drive.unbind(1),valid.unbind(1),strict=True):
                rate,target=(u+self.feedback(state)).chunk(2,dim=1)
                state=state+(target.tanh()-state)*((-rate).sigmoid()*v[:,None])
        return self.readout(state)

    def current(self,x,valid):
        p=self(x,valid).softmax(1).square()
        return POWER*((p[:,1:]-p[:,:1]).clamp_min(0.)@self.line)


def smoke():
    torch.manual_seed(8911)
    torch.set_num_threads(1)
    x=torch.randn(12,11,39)
    v=torch.arange(11)[None]<(1+torch.arange(12)[:,None]%11)
    shuffled=torch.cat((x[:,1:2],x[:,:1],x[:,2:]),1)
    for a in ARMS:
        g=Gate(a)
        assert g.current(x,v).abs().max()==0.
        opt=torch.optim.Adam(g.parameters(),lr=.004)
        for k in range(3):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(g(x,v),torch.arange(12)%5).backward()
            assert g.readout.weight.grad.norm()>0
            w=g.step.weight_hh_l0 if a=="gru"else g.feedback.weight
            assert bool(w.grad.norm()>0)==bool(k)
            opt.step()
        d=g(x,v)
        changed=x.clone()
        changed[~v]=42
        changed[:,:,32:]=750
        assert torch.equal(d,g(changed,v))
        assert torch.equal(d[1:11],g(shuffled,v)[1:11])==(a=="sorted")
        current=g.current(x,v)
        assert current.isfinite().all()and 0<current.max()<=POWER
        assert current[:,[k for k in range(17)if k not in LINKS]].abs().max()==0
    print("UPBEAT neutral, gradients, order control, bounds, metadata and padding tests OK")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    smoke()

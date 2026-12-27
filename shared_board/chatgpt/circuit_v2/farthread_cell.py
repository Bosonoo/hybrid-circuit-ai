"""FARTHREAD. Bounded, trainable correction to the existing selection logits."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from torch import nn
import torch
from torch.nn import functional as F
from loom_cell import ADDR,FEATURE,HIDDEN
from farthread_cases import ARMS
EXTRA=8576


def fields(x):
    return F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)


class Extra(nn.Module):
    """Only a view of the present line. Uses no targets, memory, time or controls."""
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.local=nn.Linear(5*FEATURE,HIDDEN)
        self.signal=nn.Linear(FEATURE,HIDDEN)
        self.wire=nn.Linear(HIDDEN,HIDDEN,bias=False)
        nn.init.zeros_(self.wire.weight)
        assert sum(w.numel()for w in self.parameters())==EXTRA

    def forward(self,x,valid):
        site=self.local(fields(x)).tanh()
        currents=self.signal(x).tanh().masked_fill(~valid[...,None],-2.)
        if self.arm=="long":
            shared=currents.amax(1,keepdim=True).expand_as(currents)
        else:
            shared=F.pad(currents,(0,0,2,2),value=-2.).unfold(1,5,1).amax(-1)
        corrected=(site*self.wire(shared.contiguous())).sum(-1)
        return (16.*torch.tanh(corrected/16.)).masked_fill(~valid,0.)


def measures(initial,change,addr,valid):
    scores=(initial+change).masked_fill(~valid,-1.e4)
    prob=scores.softmax(1)
    query=F.normalize((prob[:,None]@addr).squeeze(1),dim=1,eps=1.e-5)
    similarity=((addr@query.unsqueeze(-1)).squeeze(-1)*12.).masked_fill(~valid,-1.e4)
    return scores,similarity,query


def initial(floor,info):
    x,w,valid=info
    h=floor.window(fields(x)).tanh()
    h=h+floor.mix(h).tanh()
    return floor.saline(h)[:,:,0].contiguous(),w[:,:,:ADDR].contiguous()/math.sqrt(ADDR)


class Insert(nn.Module):
    """Same floor, also running its original gates, read, write and evidence."""
    def __init__(self,floor,correction):
        super().__init__()
        self.base=floor
        self.branch=correction

    def initial(self,n):return self.base.initial(n)
    def evidence(self,*args):return self.base.evidence(*args)
    def return_signal(self,*args):return self.base.return_signal(*args)

    def activity(self,seen):
        delta=self.branch(seen[0],seen[2])
        def update(module,args,out):
            return torch.stack((out[:,:,0]+delta,out[:,:,1]),-1)
        hook=self.base.saline.register_forward_hook(update)
        try:return self.base.activity(seen)
        finally:hook.remove()


def test():
    torch.manual_seed(235)
    from loom_cell import Floor
    net=Floor("joint",torch.zeros(4096,32)).eval().requires_grad_(False)
    x=torch.randn(8,21,FEATURE)
    w=torch.randn(8,21,256)
    valid=torch.arange(21)[None]<torch.arange(14,22)[:,None]
    x=x*valid[:,:,None]
    x[0,-1]=0.
    info=x,w,valid
    a=net.activity(info)
    z,addr=initial(net,info)
    for k in ARMS:
        extra=Extra(k)
        saved=Insert(net,extra)
        b=saved.activity(info)
        assert all(torch.equal(j,r)for j,r in zip(a,b,strict=True))
        change=extra(x,valid)
        _,scores,q=measures(z,change,addr,valid)
        assert torch.equal(q,b[2])
        scores[:,1].sum().backward()
        assert extra.wire.weight.grad.abs().sum()>0
        nn.init.normal_(extra.wire.weight,std=.2)
        extra.zero_grad()
        change=extra(x,valid)
        _,scores,q=measures(z,change,addr,valid)
        assert torch.equal(q,saved.activity(info)[2])
        scores[:,1].sum().backward()
        assert all(v.grad is not None and v.grad.abs().sum()>0 for v in extra.parameters())
        alter=x.clone()
        alter[:,10]=50
        impact=(extra(alter,valid)-change).abs()
        assert (impact[:,:2].max()>0)==(k=="long")
        alter=x.clone()
        alter[~valid]=90
        # Out-of-bounds sites in the normal pipeline are padded with zeros.
        assert torch.equal(extra(alter*valid[:,:,None],valid),change)
        assert all(torch.equal(j,r)for j,r in zip(a,net.activity(info),strict=True))
        assert not net.saline._forward_hooks
    print("FARTHREAD parity, isolation, distant influence and two-stage gradients passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    test()

"""MIDWORD. One signed change on each of two existing affine maps."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treadle_cell as old
from treadle_cell import nn,torch,F
ARMS=("full","thin","always")
N=52631190
EXTRA={"full":77521,"thin":7336,"always":7336}


class Difference(nn.Module):
    def __init__(self,w,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        assert w.device.type=="cpu"and w.ndim==2 and w.dtype==torch.float32
        if arm=="full":
            self.weight=nn.Parameter(w[:,:-1].contiguous(),requires_grad=False)
            self.bias=nn.Parameter(w[:,-1].contiguous(),requires_grad=False)
            self.energy=1000000
        else:
            u,s,v=torch.linalg.svd(w.double(),full_matrices=False)
            self.left=nn.Parameter((u[:,:8]*s[:8]).float(),requires_grad=False)
            self.right=nn.Parameter(v[:8].float().contiguous(),requires_grad=False)
            self.energy=round(1.e6*float(s[:8].square().sum()/s.square().sum().clamp_min(1e-60)))

    def forward(self,x):
        if self.arm=="full":return F.linear(x,self.weight,self.bias)
        return F.linear(F.linear(F.pad(x,(0,1),value=1.),self.right),self.left)


class Shift(nn.Module):
    def __init__(self,start,linked,arm):
        super().__init__()
        self.arm=arm
        def reverse(s):
            def delta(t):return (start[s+"."+t].detach().cpu()-linked[s+"."+t].detach().cpu())
            w=torch.cat([delta("weight"),delta("bias")[:,None]],1)
            return Difference(w,arm)
        self.enter=reverse("inlet")
        self.leave=reverse("outlet")
        assert sum(w.numel()for w in self.parameters())==EXTRA[arm]

    def forward(self,relay,x,live,cut=False):
        g=torch.ones_like(live)if self.arm=="always"else live
        if cut:g=torch.zeros_like(g)
        hidden=(relay.inlet(x)+g*self.enter(x)).tanh()
        return relay.outlet(hidden)+g*self.leave(hidden)


def advance(net,v,raw,last,signals,mode,trace,cut=False):
    base=net.relay
    live=last.ne(2).float()[:,None]
    echo=(signals*base.book[last][:,None]).sum(-1)/math.sqrt(old.b.m.BITS)
    end=(signals*base.book[3]).sum(-1)/math.sqrt(old.b.m.BITS)
    kind=(mode/4.).tanh()
    x=torch.cat((v.float(),kind,echo*3.,end*3.),-1)
    scores=net.adjustment(base,x,live,cut)
    z=torch.cat((scores,echo,end,kind,live),1)
    choice,current,_=net.treadle(z,trace)
    return old.project(base,choice,raw,signals),choice,current

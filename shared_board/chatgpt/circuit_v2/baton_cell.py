"""BATON. One learned distribution over null and the words currently visible."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_cell import torch,nn,F,Sweep,MIX,WIDTH,PARAMETERS as P
from loom_cell import FEATURE
PARAMETERS={k:n-5*(2*WIDTH[k]+1)for k,n in P.items()}
assert abs(PARAMETERS["rc"]-PARAMETERS["gru"])<=.05*PARAMETERS["rc"]


class Focus(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.left=Sweep(k)
        self.right=Sweep(k)
        n=2*WIDTH[k]
        self.site=nn.Linear(n,MIX)
        self.context=nn.Linear(n,MIX,bias=False)
        self.null=nn.Linear(n,1)
        self.pointer=nn.Linear(MIX,1)
        for module in (self.null,self.pointer):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]

    def forward(self,x,valid):
        assert x.shape[:2]==valid.shape and x.size(2)==FEATURE
        n,t,_=x.shape
        loc=torch.arange(t,device=x.device)
        length=valid.sum(1)
        rev=(length[:,None]-loc-1).clamp_min(0)
        def reverse(v):
            return v.gather(1,rev[:,:,None].expand(-1,-1,v.size(-1)))
        a,b=self.left(x),self.right(reverse(x))
        pair=torch.cat((a,b),-1)
        last=pair.gather(1,(length-1)[:,None,None].expand(n,1,pair.size(2))).squeeze(1)
        drive=(self.site(torch.cat((a,reverse(b)),-1))+self.context(last)[:,None]).tanh()
        z=self.pointer(drive).squeeze(-1).masked_fill(~valid,-1.e4)
        return torch.cat((self.null(last),z),1)

    def read(self,seen):
        x,_,valid=seen
        mass=self(x,valid).softmax(1)
        return mass,(mass[:,None,1:]@x).squeeze(1)


def check():
    torch.manual_seed(99321)
    for name in PARAMETERS:
        m=Focus(name)
        x=torch.randn(4,12,FEATURE)
        valid=torch.arange(12)[None]<torch.tensor([1,3,8,12])[:,None]
        assert (m(x,valid)[:,1:][valid]==0).all()
        with torch.no_grad():
            m.pointer.weight.normal_()
            m.null.weight.normal_()
        p,read=m.read((x,None,valid))
        assert not p[:,1:][~valid].any()and torch.allclose(p.sum(1),torch.ones(4))
        xx=x.clone()
        xx[~valid]=999.
        obs=m.read((xx,torch.randn_like(x),valid))
        assert all(torch.equal(s,t)for s,t in zip((p,read),obs))
        # Companion rows, padding and an examiner field cannot change this row's result.
        short=m.read((x[:1,:1],None,valid[:1,:1]))[1]
        assert torch.allclose(read[:1],short,atol=1.e-5)
        read.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters())
        print("BATON",name,PARAMETERS[name],"isolation, input mask and gradient checks passed")


if __name__=="__main__":check()

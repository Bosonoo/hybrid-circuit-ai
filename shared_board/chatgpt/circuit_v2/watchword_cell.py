"""WATCHWORD. One jointly learned distribution. The same eight command currents."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from quilt_cell import Gate as Parent,PARAMETERS
from watchword_cases import FIT


def contest(r):
    """Keep all relative non-hold odds. Hold competes with the average drive."""
    other=torch.cat((r[:,:1],r[:,2:]),dim=1)
    # log E exp(x) - E x >= 0, zero with equal drives.
    difference=other-other.mean(1,keepdim=True)
    rise=torch.logsumexp(difference,dim=1,keepdim=True)-math.log(other.shape[1])
    return torch.cat((r[:,:1],r[:,1:2]+rise,r[:,2:]),dim=1)


class Gate(Parent):
    def __init__(self,k,variant):
        super().__init__(k)
        assert variant in FIT
        self.variant=variant

    def forward(self,x,valid,broadcast=False):
        score,position=super().forward(x,valid,broadcast)
        adjusted=contest(score)
        return (adjusted if self.variant=="split"else score),position


def check():
    torch.manual_seed(2851665)
    for scale in (0.,.3,3.,50.,10000.):
        x=(torch.randn(24,8,dtype=torch.float64)*scale).requires_grad_(True)
        select=(0,2,3,4,5,6,7)
        other=x[:,select]
        z=contest(x)
        p=z.softmax(1)
        risk=(x[:,1]-other.mean(1)-math.log(7)).sigmoid()
        reference=torch.stack((risk,(1-risk)),dim=1)
        assert torch.allclose(p[:,1],reference[:,0],atol=1.e-11)
        assert torch.allclose(p[:,select],reference[:,1:]*other.softmax(1),atol=1.e-11)
        assert torch.equal(z[:,select],other)
        assert torch.all(p[:,1]+1.e-11>=x.softmax(1)[:,1])
        assert torch.allclose(contest(x+7.5),z+7.5,atol=1.e-11)
        if not scale:assert torch.allclose(z,x,atol=1.e-11)
        loss=-z.log_softmax(1)[torch.arange(24),torch.arange(24)%8].mean()
        g,=torch.autograd.grad(loss,x)
        assert torch.isfinite(g).all()and torch.allclose(g.sum(1),g.new_zeros(24),atol=1.e-11)
    for k in ("rc","gru"):
        old=Parent(k)
        p=torch.randn(7,21,40)
        mask=torch.arange(21)[None,:]<(torch.arange(7)+2)[:,None]
        x,site=old(p,mask)
        for v in FIT:
            new=Gate(k,v)
            new.load_state_dict(old.state_dict(),strict=True)
            assert sum(w.numel()for w in new.parameters())==PARAMETERS[k]
            y,addr=new(p,mask)
            assert torch.equal(site,addr)and torch.allclose(x,y,atol=1.e-6)
    print("WATCHWORD odds, shift, extremes, derivatives and parameter checks pass")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    check()

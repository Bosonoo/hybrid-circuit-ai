"""SPAREKEY. Synthetic tensor controls, without an alphabet or stored weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_cell import SHAPES,scale,torch


def test():
    a=torch.eye(4).expand(4,-1,-1).clone()
    a[:2,1]=a[:2,0]
    p=torch.zeros_like(a)
    p[0:3,0,2]=1.
    p[0,1,2]=1.
    p[1:3,1,3]=1.
    assert scale(a,p,"redundant")[:2,:2].sum()==0.
    assert scale(a,p,"share")[:2,:2].sum()==2.
    assert torch.equal(scale(a,p,"conflict")[:,:2],torch.tensor([[1.,1.],[0.,0.],[1.,1.],[1.,1.]]))
    torch.manual_seed(28089)
    a=torch.nn.functional.normalize(torch.randn(7,13,64),dim=-1)
    a[:,2:5]=a[:,:1]
    p=torch.randn(7,13,14).softmax(2)[:,:,:-1]
    permutation=torch.randperm(13)
    for k in SHAPES:
        w=scale(a,p,k)
        assert 0.<=w.min()and w.max()<=1.
        assert torch.allclose(w[:,permutation],scale(a[:,permutation],p[:,permutation][:,:,permutation],k),atol=2.e-6)
    assert torch.equal(scale(a,p,"sham"),scale(a,p,"conflict"))
    mass=lambda k:(p.sum(-1)*scale(a,p,k)).sum(-1)
    assert torch.allclose(mass("conflict"),mass("global"))
    print("SPAREKEY identity, agreement, contradiction, permutation and equal total checked")


if __name__=="__main__":test()

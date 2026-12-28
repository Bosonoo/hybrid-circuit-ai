"""Loss isolation, allocation and held instructions for PLOTPOINT."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import plotpoint_sites as site
from plotpoint_teach import relocate,torch


def test():
    generic=torch.tensor([True,True,True,True,True,True,False,False])
    scores=torch.arange(8,dtype=torch.float32,requires_grad=True)
    mask=torch.tensor([[1,0,2,0,0,0,0,0],[0,1,0,2,0,0,0,0],[1,1,1,1,0,0,0,0]])
    assert relocate(scores,generic,mask*0,0)is None
    plain=scores[generic].mean()/3.
    old=torch.autograd.grad(plain,scores,retain_graph=True)[0]
    for k in (0,1):
        cost=plain+relocate(scores,generic,mask,k)
        grad=torch.autograd.grad(cost,scores,retain_graph=True)[0]
        assert torch.allclose(grad.sum(),old.sum())and torch.equal(old[4:],grad[4:])
        assert torch.all(grad[mask[k]>0]>old[mask[k]>0])and (grad>=0).all()
        remaining=(mask[2]>0)&(mask[k]==0)
        torch.testing.assert_close(grad[remaining],old[remaining]*(1-site.SHARE))
    print("PLOTPOINT mass, old sites, both offsets and silence passed.")


if __name__=="__main__":test()

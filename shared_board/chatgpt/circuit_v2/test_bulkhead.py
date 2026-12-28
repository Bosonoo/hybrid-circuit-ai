"""BULKHEAD. Check earlier contacts, projection, initial voltage, gradients and masks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bulkhead_cell as cell
from bulkhead_fit import COURSE
from switchplate_cell import Contact,FEATURE
from bulkhead_cell import torch,F,ARMS


def main():
    torch.set_num_threads(1)
    torch.manual_seed(445015)
    probe=Contact().eval().requires_grad_(False)
    x=torch.randn(4,11,FEATURE)
    valid=torch.arange(11)[None,:]<torch.tensor([11,6,9,3])[:,None]
    x=x*valid[:,:,None]
    v=torch.randn(4,11,256)
    seen=x,v,valid
    views=cell.currents(probe,seen)
    assert torch.equal(probe.open(views[1]),probe(seen)[0])
    z=v.clone()
    z[~valid]=800.
    assert all(torch.equal(a,b)for a,b in zip(views,cell.currents(probe,(x,z,valid)),strict=True))
    for arm in ARMS:
        net=cell.Charge(arm)
        assert sum(p.numel()for p in net.parameters())==65
        goal=torch.tensor([[1.],[0.],[0.],[1.]])
        before=net(views)
        assert not before.any()and (before.sigmoid()==.5).all()
        F.binary_cross_entropy_with_logits(before,goal).backward()
        assert net.weight.grad.norm()>0 and not any(p.grad is not None for p in probe.parameters())
    print("BULKHEAD",len(COURSE),"calibrators, zero start, gradients, masks and contact parity")


if __name__=="__main__":main()

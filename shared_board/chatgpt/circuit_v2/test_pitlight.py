"""PITLIGHT. Check permission algebra, sparse controls, gradients and frozen memory views."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pitlight_cell import (torch,create,adjustment,present,permission,learn,LOG2,parent)
from duologue_fit import fingerprint


def test():
    torch.set_num_threads(1)
    torch.manual_seed(787955)
    z=torch.randn(512,3,dtype=torch.float64,requires_grad=True)*32
    a,q,r=z.unbind(-1)
    w=present(z,"split")
    prob=w.softmax(1)
    agree=lambda x,y:torch.testing.assert_close(x,y,rtol=1.e-10,atol=1.e-10)
    agree(prob[:,1],torch.sigmoid(q-.5*(a+r)-LOG2))
    agree(w[:,0]-w[:,2],a-r)
    agree(adjustment(z),adjustment(z.flip(1)))
    agree(adjustment(z),adjustment(z+47))
    u=z.detach().clone()
    u[:,2]=u[:,0]
    assert torch.equal(present(u,"split"),u)
    assert torch.isfinite(present(z*500,"split")).all()
    # Difference between methods cannot affect total permission at fixed average.
    d=torch.stack((a+4,q,r-4),1)
    agree(present(d,"split").softmax(1)[:,1],prob[:,1])
    v=present(z,"split").log_softmax(1)
    allow=torch.logaddexp(v[:,0],v[:,2])-v[:,1]
    grad,=torch.autograd.grad(allow.sum(),z)
    agree(grad,z.new_tensor([.5,-1.,.5]).expand_as(z))
    assert (prob[:,1]+1.e-11>=z.softmax(1)[:,1]).all()
    assert torch.equal(present(z,"equal"),z)and torch.equal(present(z,"constant",0),z)
    goals=torch.arange(32)%4
    off=torch.where(goals<2,-1,4)
    def example():
        return torch.randn(32,18,136),None,torch.ones(32,18,dtype=torch.bool)
    paths=[(example(),goals,off,off)for _ in range(2)]
    view=example(),torch.arange(32)%2
    m=parent.cell.create(1,"middlecov")
    loss,row=parent.lesson(m,paths,view,"equal")
    loss.backward()
    original=fingerprint([p.grad for p in m.parameters()])
    for mode in ("equal","practice","split","together"):
        net=create(1,mode)
        assert fingerprint(net.state_dict())==fingerprint(m.state_dict())
        x,rec=learn(net,paths,view,mode)
        x.backward()
        assert sum(p.numel()for p in net.parameters())==7047
        if mode=="equal":
            assert torch.equal(loss,x)and original==fingerprint([p.grad for p in net.parameters()])
            assert all(rec[k]==v for k,v in row.items())
        g=net.intent.weight.grad
        assert ((g[0]+g[2])/2-g[1]).norm()>0 and (g[0]-g[2]).norm()>0
        assert net.kind.weight.grad.norm()>0 and net.at.weight.grad.norm()>0
    print("PITLIGHT factorisation, constant shift, symmetry, original loss and gradient, 7047 passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()

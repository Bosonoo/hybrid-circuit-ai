"""The revised objective must punish conflicts and have no fixed assignment."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seating_run as r


def test():
    r.configure()
    assert r.task.check()==r.LOCK
    trial=torch.eye(6)[None,:5]
    assert r.alg.loss(trial,False).item()==0
    assert r.alg.loss(trial[:,:1].expand(-1,5,-1),False).item()>10.
    assert r.alg.loss(trial[:,:1].expand(-1,5,-1),True).item()>1.
    rig=trial[:,:1].expand(-1,5,-1).clone()
    rig[:,:3]=trial[:,2:3]
    assert not r.alg.loss(rig,True).item()
    assert r.alg.loss(rig,False).item()>10.
    weights=torch.full_like(trial,1/6)
    assert np.allclose(np.exp(-5*r.alg.loss(weights,False).item()),720/(6**5))
    rng=np.random.default_rng(711)
    y=torch.from_numpy(rng.random((16,5,6)))
    raw=r.alg.loss(y,False)
    assert torch.allclose(raw,r.alg.loss(y[:,[2,3,4,0,1]],False))
    assert torch.allclose(raw,r.alg.loss(y[:,:,[1,4,3,0,2,5]],False))
    assert not torch.allclose(r.alg.loss(y,True),r.alg.loss(y[:,[2,3,4,0,1]],True))
    batch=r.task.old.old.batch(rng,"train",10,1)
    z=r.alg.training_data(batch,None)
    for k in r.alg.KINDS:
        net=r.alg.build(r.alg.BASE[k],1)
        loss=r.alg.objective(net,z,k.endswith("only"))
        loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())
        old=r.prior.alg.build(r.alg.BASE[k],1)
        assert all(torch.equal(a,b) for a,b in zip(net.parameters(),old.parameters(),strict=True))
    print(r.LOCK,"exclusive assignment, gradients, initial parity passed")


if __name__=="__main__":
    test()

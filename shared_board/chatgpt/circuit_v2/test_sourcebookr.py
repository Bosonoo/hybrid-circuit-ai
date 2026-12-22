"""The revised objective must punish conflicts and have no fixed assignment."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebookr_run as r


def test():
    r.configure()
    assert r.task.check()==r.LOCK
    trial=torch.eye(4)[None,:3].contiguous()
    assert r.alg.joint(trial,None).item()==1.
    assert r.alg.joint(trial[:,:1].expand(-1,3,-1),None).item()==0.
    weights=torch.full_like(trial,.25)
    assert r.alg.joint(weights,None).item()==24./64
    rng=np.random.default_rng(711)
    y=torch.from_numpy(rng.random((16,3,4)))
    raw=r.alg.joint(y,None)
    assert torch.allclose(raw,r.alg.joint(y[:,:,[1,2,3,0]],None))
    assert not torch.allclose(raw,r.alg.joint(y,rng))
    assert (raw<=y.sum(-1).prod(-1)).all()
    batch=r.task.old.batch(rng,"train",10,1)
    z=r.alg.training_data(batch,None)
    for k in r.alg.KINDS:
        net=r.alg.build(r.alg.BASE[k],1)
        loss=r.alg.objective(net,z,rng if k.endswith("sham") else None)
        loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())
        old=r.prior.alg.build(r.alg.BASE[k],1)
        assert all(torch.equal(a,b) for a,b in zip(net.parameters(),old.parameters(),strict=True))
    print(r.LOCK,"exclusive assignment, gradients, initial parity passed")


if __name__=="__main__":
    test()

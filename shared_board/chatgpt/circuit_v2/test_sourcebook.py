"""Fixture checks. No held scoring and no model updates."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_run as run
from sourcebook_run import body,alg,judge,task


def test():
    run.configure()
    assert task.check()==run.LOCK
    for s in task.NAMES+task.FRESH+("Az","ZY",""):
        assert body.letters(body.voltage(s))==s
    assert body.letters(np.zeros(72))=="?"
    a=task.batch(np.random.default_rng(191),"train",4,1)
    x,y,q,neutral=alg.training_data(a,None)
    b,d=y.shape[:2]
    assert (b,d)==(4,5)  # opening, earlier change, latest event, distraction, offered page
    sizes=[]
    for key in alg.KINDS:
        net=alg.build(key,1)
        sizes.append(run.numbers(net)["parameters"])
        loss=alg.objective(net,(x,y,q,neutral))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        # Projecting an arbitrary value table after the update must equal updating
        # the projection. This is the identity used to fit with occurrence targets.
        weights=torch.randn(72,5)
        z,v=judge.observe([item.history[0] for item in a])
        state=net.empty(b)
        state=state._replace(values=torch.rand_like(state.values))
        compressed=state._replace(values=state.values.matmul(weights))
        v1,p1,r1=net.tick(z,v,body.SELF,state)
        v2,p2,r2=net.tick(z,v.matmul(weights),body.SELF,compressed)
        assert torch.equal(p1,p2) and torch.equal(v1.volts,v2.volts)
        assert torch.allclose(v1.values.matmul(weights),v2.values,atol=5e-6,rtol=1e-5)
        assert torch.allclose(r1.matmul(weights),r2,atol=5e-6,rtol=1e-5)
        assert v1.values.abs().max()<1.00001
        # Different files must not affect the original decision or any other output.
        asked=[]
        _,routes,w=judge.review(net,v1,[r.questions[0] for r in a],
            lambda j:asked.append(j) or "A different paper","ordinary")
        assert asked==[j for j,k in enumerate(routes) if k==1]
        denied,_,w1=judge.review(net,v1,[r.questions[0] for r in a],lambda j:1/0,"deny")
        assert torch.equal(w,w1)
        assert len(judge.exam(net,a))==len(a)
    assert sizes[0]==sizes[2] and abs(sizes[0]-sizes[1])<.03*sizes[0]
    print(run.LOCK,sizes,"projection identity and pre-inspection isolation passed")


if __name__=="__main__":
    test()

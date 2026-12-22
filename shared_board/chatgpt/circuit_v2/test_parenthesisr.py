"""PARENTHESISR. Test parity, gate isolation, update gradients and teacher independence."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_run as run
from parenthesisr_run import cell,task
from parenthesisr_exam import body,frozen


def test():
    assert not sys.flags.optimize and task.lock()==run.LOCK
    run.study.old.old.configure()
    torch.manual_seed(1113)
    sample=next(task.batches(1))
    for kind in ("circuit","gru"):
        net=body.Cell(kind).requires_grad_(False)
        state=net.empty(8)
        x,v=frozen.observe([r.history[-1] for r in sample[:8]])
        state=cell.State(torch.randn_like(state.volts),torch.randn_like(state.values))
        v0,s0,r0=net.tick(x,v,body.OWNER,state)
        for a in task.ARMS:
            probe=cell.build(net,a)
            new,s,r=probe.tick(x,v,body.OWNER,state)
            assert torch.equal(new.volts,v0.volts) and torch.equal(new.values,v0.values)
            assert torch.equal(s,s0) and torch.equal(r,r0)
            if a=="frozen":
                continue
            params=cell.training(probe)
            error,lines,words=cell.update(probe,sample)
            assert words>lines>32
            error.backward()
            assert all(torch.isfinite(u.grad).all() for u in params)
            assert sum(float(u.grad.abs().sum()) for u in params)>0.
            z,attention=probe.sense(x)
            direct=probe.charge(z,attention,v,body.OWNER,state)
            changed=probe.charge(z,attention,-v,body.OWNER,state)
            assert torch.equal(changed.volts,direct.volts)
            assert not torch.equal(changed.values,direct.values)
            assert torch.equal(direct.values,probe.tick(x,v,body.OWNER,state)[0].values)
        left=cell.build(net,"rows")
        with torch.no_grad():
            left.permission.bias.copy_(torch.tensor([-1.,-.1,-.3,.25]))
        right=cell.build(net,"exchange")
        right.load_state_dict(left.state_dict())
        old=state.volts
        g=net.hold(v0.volts).sigmoid()
        assert torch.allclose(torch.roll(left.rate(z,v0.volts,old)/g,1,dims=1),
                 right.rate(z,v0.volts,old)/g,rtol=2e-6,atol=1e-7)
    print("PARENTHESISR parity, causality, gradients, reassignment",task.lock())


if __name__=="__main__":
    test()

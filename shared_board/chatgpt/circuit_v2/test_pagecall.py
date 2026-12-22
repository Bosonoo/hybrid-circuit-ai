"""PAGECALL. Check causal isolation, split, scoring granularity and formulae."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecall_run as run
from pagecall_run import cell,task,probe


@torch.no_grad()
def test():
    run.old.configure()
    assert task.check()==run.LOCK
    for kind in ("circuit","gru"):
        net=run.old.alg.build(kind,1)
        trials=task.held("extra")
        blind=[SimpleNamespace(history=s.history,questions=s.questions) for s in trials]
        p,v=probe.before(net,blind,"intact")
        a,b=probe.before(net,blind,"missing")
        c,d=probe.before(net,blind,"quarter")
        assert torch.equal(p,a) and torch.equal(a,c) and not torch.equal(b,d)
        torch.testing.assert_close(d,.25*v+.75*b)
        m=cell.contacts(p,v)
        assert len(m)==4 and torch.equal(m["joint"],m["sham"])
        assert torch.equal(m["blind"],cell.contacts(a,b)["blind"])
        y=torch.zeros(len(p))
        w={k:cell.calibrate(x,y) for k,x in m.items()}
        assert all(not cell.request(p,v,w,name).any() for name in m)
        assert (cell.request(p,v,w,"always")==net.route(p).eq(2)).all()
        memory=torch.arange(1280).view(256,5)%7==2
        assert torch.equal(torch.from_numpy(probe.unpack(probe.pack(memory))),memory)
    assert sum(len(t) for t in task.practice(1))==512
    print("PAGECALL seal, same words, no future inputs, signed attenuation, denial and packed rows passed")


if __name__=="__main__":
    test()

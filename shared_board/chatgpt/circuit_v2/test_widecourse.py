"""WIDECOURSE. Check construction, paired identity, event order, scoring and display secrecy."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widecourse_run as run
from widecourse_run import task,alg,body,judge


def test():
    run.configure()
    assert task.check()==run.LOCK
    from timecopy_cases import FORMS
    from sequel_cases import LATER
    spoken={task.words(s) for group in task.bank(False,True)+task.orig.TRAIN for s in group}
    assert not spoken.intersection(map(task.words,LATER+sum(FORMS,())))
    for seed in (1,2,3):
        starts=[alg.build(alg.BASE.get(k,k),seed) for k in ("circuit","names","frames","rich")]
        assert all(all(torch.equal(x,y) for x,y in zip(one.parameters(),starts[0].parameters(),strict=True)) for one in starts)
        run0=[alg.experience(seed,k,9) for k in ("all","names","frames","rich","grurich")]
        for u,levels in enumerate(zip(*run0,strict=True)):
            a,b,c,d,e=levels
            assert d==e and alg.count(a)[1]==alg.count(b)[1] and alg.count(c)[1]==alg.count(d)[1]
            assert [x.target for x in a]==[x.target for x in c]
            assert [x.target for x in b]==[x.target for x in d]
            for z in levels:
                for l,r in zip(z[::2],z[1::2],strict=True):
                    assert l.questions==r.questions and l.shown==r.shown and l.target[1]!=r.target[1]
                    assert sum(x!=y for x,y in zip(l.history,r.history,strict=True))==1
                    for i in (0,1,2):
                        assert l.target[i] in body.symbols(" ".join(l.history)) or any(
                                   l.target[i] in body.symbols(t) for t in l.history)
                    assert l.target[3]==body.symbols(l.shown)[0]
    for k in ("circuit","gru"):
        net=alg.build(k,1)
        r=task.held("far")[:4]
        v=judge.exam(net,r)
        assert v==judge.exam(net,r)
        z=net.empty(2)
        zq=judge.unfold(z,5)
        def fail(ix):
            raise AssertionError("saw the file despite denial")
        judge.review(net,zq,list(r[0].questions)*2,fail,"deny")
        net.zero_grad(set_to_none=True)
        batch=next(alg.experience(1,"rich",1))
        loss=alg.objective(net,alg.training_data(batch,None),False)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(a.grad).all() for a in net.parameters())
    print("WIDECOURSE seal, independent changes, matching starts, gradient, outcome and denial passed")


if __name__=="__main__":
    test()

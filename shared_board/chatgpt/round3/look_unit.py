"""Test mechanics with random weights and a practice scene before scoring."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from look_world import generate,display,unseen
from look_cell import Reader,K,ARMS,fingerprint
from look_fit import consequences


def checks():
    torch.manual_seed(396871)
    group=generate(238061,"night",8,False)
    assert not any(unseen(z) for z in (group.samples>.5).reshape(-1,16))
    frame=display(group.paper,group.start)
    for f in "CG":
        net=Reader(f)
        st=net.show(net.initial(8),group.samples[:,0])
        before=fingerprint(st)
        obs,op=net.prepare(st,frame,group.start)
        assert fingerprint(st)==before
        a,b=net.inspect(obs,frame,group.start,op.centre)
        for k in range(K):
            q,v=net.inspect(obs,frame,group.start,op.centre[:,k:k+1])
            assert torch.allclose(q,a[:,k:k+1]) and torch.equal(v,b[:,k:k+1])
        x,truth=consequences(net,group)
        assert x.shape==(8,K,9) and truth.shape==(8,K)
        assert x.min()>=-1. and x.max()<=1.
        net.gaze(x).mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.gaze.parameters())
        for arm in ARMS:
            extra=group.targets[:,0] if arm=="oracle" else torch.rand(8,K)
            a=net.step(st,frame,group.start,arm,extra)
            again=net.step(st,frame,group.start,arm,extra)
            assert fingerprint((*a[0],*a[1:]))==fingerprint((*again[0],*again[1:]))
            assert before==fingerprint(st)
        print(f,"shape and replay checks",sum(t[0].numel()*t.element_size() for t in st))


if __name__=="__main__":
    torch.set_num_threads(1)
    checks()

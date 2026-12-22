"""TURNVOTE. Physical bounds, silent steps, permutation, replay and non-overlap."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnvote_run as r
from turnvote_run import p,cell,torch


def run():
    torch.set_num_threads(1)
    torch.manual_seed(70931)
    x=torch.rand(5,117)*2-1
    q=torch.randn_like(x)
    z=torch.randn_like(x)
    y=cell.charge(x,q,z)
    assert y.abs().max()<=1.
    assert torch.allclose(y,(1-z.sigmoid())*x+z.sigmoid()*q.tanh(),atol=3.e-7)
    for mode,n in zip(cell.MODES,(68962,68962,69253),strict=True):
        net=cell.Vote(mode)
        assert cell.count(net)==n
        ids=[[123,211,924,515],[515,924,211,123],[123,211]]
        b=net(r.pad(ids))
        assert bool(b[0]==b[1])==(mode=="sorted")
        assert abs(float(b[2].detach())-float(net(r.pad(ids[2:])).detach()[0]))<=1.e-6
        state=-.7
        assert max(state,net.drive([]))==state
        b.sum().backward()
        assert all(torch.isfinite(q.grad).all() and q.grad.abs().sum()>0 for q in net.parameters())
    d=p.tape()
    assert len(d)==4263 and p.overlap(d)["held_sorted"]==0
    assert p.cases.lock()==p.LOCK
    assert r.batches(1,2640)!=r.batches(2,2640)
    print(p.LOCK,p.overlap(d))


if __name__=="__main__":
    run()

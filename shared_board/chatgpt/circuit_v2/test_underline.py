"""Supervision stays in the loss, plus counterfactual and provenance checks."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underline_run as u


def test():
    assert u.c.lock()==u.LOCK
    y,z=u.tag_positions(u.course())
    assert y.shape==z.shape==(1536,6)
    assert y.min()>=0 and y.max()<32
    assert torch.equal(y.sort(1).values,z.sort(1).values)
    assert int((y==z).sum())<4000
    for group in ("roles","style"):
        rows=u.c.build(group)
        assert len(rows)==128
        for a,b in zip(rows[::2],rows[1::2]):
            assert a["asks"]==b["asks"] and a["targets"]==b["targets"][3:]+b["targets"][:3]
            assert len(set(a["targets"]))==6
    net=u.r.fresh("local",1)
    q=torch.randn(4,6,32,72)
    q[:,:,:,-1]=1
    words=torch.zeros(4,32,10,dtype=torch.long)
    words[:,:,0]=torch.arange(32)[None]+33
    words[:,:,1]=3
    sheet=u.cell.Sheet(q[:,0],words)
    bank=net.load_pair((sheet,sheet),torch.ones(4))
    out=net.hear(bank,q)
    tag=words[:,:6]
    before=out.value.clone()
    a=u.loss(net,out,tag,y[:4],0.)[0]
    b=u.loss(net,out,tag,z[:4],0.)[0]
    assert torch.equal(a,b)
    g=u.loss(net,out,tag,y[:4],.1)[0]
    g.backward()
    assert torch.equal(before,out.value)
    assert g>a and net.local.weight.grad.abs().sum()>0
    assert torch.isfinite(net.local.weight.grad).all()
    print("UNDERLINE supervision checks",len(u.course()),int((y==z).sum()),u.LOCK)


if __name__=="__main__":
    torch.set_num_threads(1)
    test()

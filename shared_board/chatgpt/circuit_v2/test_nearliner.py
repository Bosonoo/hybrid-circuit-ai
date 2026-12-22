"""NEARLINER. Verify split, no position label, stop convention, signs and empty response."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nearliner_run as r
from nearliner_run import task,cell,body,torch


def test():
    torch.set_num_threads(1)
    torch.manual_seed(44)
    assert task.lock()==r.LOCK and r.random_order(1)[0].shape==(600,64)
    t=[("Ane wrote some words.","Ane"),("At night Bebo stood up.","Bebo"),("","")]
    x,y=r.observe([s for s,w in t])
    gold=r.labels(t)
    assert r.check(gold,gold).tolist()==[True,True,False]
    after=gold.clone()
    after[:,54:]=0.
    assert r.check(after,gold).tolist()==[True,True,False]
    after[1,6]=0.
    assert r.check(after,gold).tolist()==[True,False,False]
    for name in ("circuit","gru"):
        net=body.Cell(name).requires_grad_(False)
        heads={k:torch.randn(16 if k=="shape" else 32) for k in cell.FIT}
        z,mask=cell.field(net,x)
        for q in cell.ARMS:
            w=heads.get(q)
            p=cell.project(net,x,q,w)
            a=cell.display(net,x,y,q,w)
            assert torch.equal(-a,cell.display(net,x,-y,q,w))
            assert torch.equal(a,cell.display(net,x,y,q,w))
            assert not a[-1].any() and not p[-1].any()
            if q in cell.FIT:
                w=torch.zeros_like(w,requires_grad=True)
                mse=r.held(cell.part(z,q),mask,y,gold,w,q)
                mse.backward()
                assert w.grad.abs().sum()>0 and torch.isfinite(w.grad).all()
        assert torch.equal(cell.display(net,x,y,"old",None),net.inspect(x,y))
        assert r.check(cell.display(net,x,y,"first",None),gold).tolist()==[True,False,False]
    x=torch.zeros(1,5,32)
    m=torch.tensor([[1.,1.,0.,1.,0.]])
    w=torch.zeros(32)
    forward=cell.select(x,m,w,"relay")
    backward=cell.select(x,m,w,"reverse")
    assert torch.allclose(forward,torch.tensor([[4.,2.,0.,1.,0.]])/7.)
    assert torch.allclose(backward,torch.tensor([[1.,2.,0.,4.,0.]])/7.)
    assert torch.allclose(cell.select(x,m,w,"plain"),m/3.)
    assert not cell.select(x,torch.zeros_like(m),w,"relay").any()
    print("NEARLINER",r.LOCK)


if __name__=="__main__":
    test()

"""Confirm that the optional loss cannot alter a frozen inference or separate equal prefixes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_spotlight
import spotlightr_cell as m
import spotlight_cell as old
from spotlightr_cell import torch,Filter


def test():
    test_spotlight.test()
    torch.manual_seed(9362)
    x=torch.randn(7,11,128).tanh()
    live=torch.ones_like(x[:,:,0],dtype=torch.bool)
    labels=live.long()*0
    labels[:5,2:4]=1
    labels[:5,5:7]=2
    model=Filter()
    a,w=m.feedback(model,x,live,labels,"both")
    z,v=old.feedback(model,x,live,labels,"both")
    assert torch.equal(a,z) and torch.equal(w,v)
    b,w2=m.feedback(model,x,live,labels,"share")
    assert b>a and torch.equal(w2,w)
    c,w3=m.feedback(model,x,live,labels.roll(3,1),"share")
    assert c!=b and torch.equal(w3,w)
    b.backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in model.parameters())
    fake=torch.tensor([[.1,.1,.7,.9,.1],[.1,.9,.1,.1,.1]])
    tag=torch.tensor([[0,0,1,1,2],[0,0,0,0,0]])
    penalty=lambda u:m.share(u,tag,torch.ones_like(tag,dtype=torch.bool))
    assert penalty(fake)<penalty(fake.roll(1,1))and penalty(fake)>penalty(fake[:]*.7)
    x[1,:7]=x[0,:7]
    output,g,r=m.inspect(model,x,live,"both")
    w=m.expanded(g,r)
    assert torch.equal(g[0,:7],g[1,:7])and torch.equal(r[0,:7],r[1,:7])
    assert torch.allclose(w[0,:7]/w[0,:7].sum(),w[1,:7]/w[1,:7].sum(),atol=2.e-6)
    print("SPOTLIGHTR controls passed")


if __name__=="__main__":
    torch.set_num_threads(1)
    test()

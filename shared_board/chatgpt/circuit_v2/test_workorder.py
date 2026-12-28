"""Exercise the changed evidence path on CPU. The full run also checks it with the real starts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_cell as cell
from bobbin_cell import Drive
from workorder_cell import torch,F
from types import SimpleNamespace
from loom_cell import VALUE,FEATURE


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(177)
    torch.use_deterministic_algorithms(True)
    n,t=4,8
    inlet=Drive()
    with torch.no_grad():inlet.send.weight.normal_(0.,.03)
    net=SimpleNamespace(inlet=inlet)
    x=torch.randn(n,t,FEATURE)
    words=torch.randn(n,t,VALUE).sign()
    valid=torch.ones(n,t,dtype=torch.bool)
    seen=(x,words,valid)
    raw=F.normalize(torch.randn(n,15,32),dim=-1)
    want=torch.zeros(n,t)
    want[:,2]=26.
    on=torch.ones(n,1)
    exact=inlet(raw,seen,"focus")
    plain=cell.drive(net,raw,seen,want,on,"tool")
    off=cell.drive(net,raw,seen,want,on*0.,"need")
    out=cell.drive(net,raw,seen,want,on,"need")
    assert torch.equal(plain,off)and torch.equal(off,exact)and not torch.equal(out,exact)
    assert out.abs().max()<=1.
    changed=cell.drive(net,raw,seen,want.roll(1,1),on,"need")
    assert (changed-out).abs().amax(1).min()>.01
    shuffled=raw.clone()
    shuffled[:,5:]=raw[:,5:].roll(1,0)
    assert torch.equal(cell.drive(net,shuffled,seen,want,on,"need"),out)
    # A session with no trigger remains identical in a mixed batch.
    on2=on.clone()
    on2[::2]=0.
    mixture=cell.drive(net,raw,seen,want,on2,"need")
    assert torch.equal(mixture[::2],exact[::2])and torch.equal(mixture[1::2],out[1::2])
    mixture.square().mean().backward()
    assert all(torch.isfinite(p.grad).all()and p.grad.abs().max()>0 for p in inlet.parameters())
    print("WORKORDER cut, evidence, mixed batch and gradients OK")


if __name__=="__main__":verify()

"""ENDCAP. Non-leakage and exact pulse checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from endcap_cases import audit,validate,ARMS
from endcap_cell import torch,Link,excitation
from treadle_cell import Advance
from brocade_verify import Lexicon


def test(home):
    torch.set_num_threads(1)
    torch.manual_seed(273891)
    audit()
    validate(Lexicon(home,1))
    prev=torch.eye(15)
    x=torch.ones(15,52)
    x[:,32:47]=0.
    a=excitation(x,prev,"forward")
    b=excitation(x,prev,"reverse")
    assert torch.equal(a[:,2:].T,b[:,2:])
    assert torch.equal(a,2.*excitation(x,prev,"half"))
    assert a.sum()==24*12 and not a[:,:2].any()
    assert not a[4::5].any()and not b[::5].any()
    x[1,32+2]=.85
    x[2,17+2]=.7
    assert not excitation(x,prev,"forward")[1:3].any()
    x[:,-1]=0.
    start=Advance("carry")
    for mode in ARMS:
        z=Link(start,mode)
        assert sum(p.numel()for p in z.parameters())==sum(p.numel()for p in start.parameters())
        assert torch.equal(z(x,prev)[0],start(x,prev)[0])
        assert not excitation(x,prev,mode).any()
    x=torch.randn_like(x)
    assert torch.equal(Link(start,"normal")(x,prev)[0],start(x,prev)[0])
    print("ENDCAP boundary, stop, cold start and equivalence passed")


if __name__=="__main__":test(Path(sys.argv[1]))

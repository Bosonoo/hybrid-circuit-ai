"""FOLLOWSPOTLIVE. One step, reset, restart, absence, and a fixed uniform control."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from followspotlive_cell import Focus,torch
from spotlight_cell import Filter
from longview_cell import Goal,VIEWS
from foyer_teach import Sum


@torch.no_grad()
def check():
    torch.manual_seed(786301)
    original=Sum(Goal(640,next(iter(VIEWS)),False))
    original.speed="slow"
    f=Filter()
    base=Focus(original,f,"uniform")
    net=Focus(original,f,"select")
    x=torch.randn(3,13,640)
    tok=torch.tensor([[0,1,8,67,16,278,3,2,13,31,3,1,17]]*3)
    b=original.initial(3)
    c=base.initial(3)
    d=net.initial(3)
    old=None
    for j in range(tok.size(1)):
        y,t=x[:,j:j+1],tok[:,j:j+1]
        ref,b=original(y,t,b)
        current,c=base(y,t,c)
        out,d=net(y,t,d)
        assert torch.equal(ref,current)and torch.equal(out,current)
        assert all(torch.equal(p,q)for p,q in zip(c[:-1],b,strict=True))
        assert all(torch.equal(p,q)for p,q in zip(d[:4],b[:4],strict=True))
        if j==5:
            old=tuple(q.clone()for q in d)
            assert not torch.equal(d[-2],b[-1])
        if 6<=j<=10:
            assert all(torch.equal(d[k],old[k])for k in (-1,-2))
        if j in (0,1,11):assert not any(d[k].any()for k in (-1,-2))
    _,full=net(x,tok,net.initial(len(tok)))
    _,resume=net(x[:,6:],tok[:,6:],old)
    for s in (full,resume):
        assert all(torch.allclose(p,q,atol=2.e-6,rtol=0.)for p,q in zip(d,s,strict=True))
    print("FOLLOWSPOTLIVE causal step, state, reset, restart and ordinary parity")


if __name__=="__main__":check()

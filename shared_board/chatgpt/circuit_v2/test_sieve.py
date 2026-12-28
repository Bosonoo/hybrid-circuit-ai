"""SIEVE. Exact neutrality, delayed influence, reset and absence checks, no checkpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sieve_fit import Select,Current,torch,m,init,features,VARIANTS
from buckle_cell import Pulse


@torch.no_grad()
def check():
    torch.manual_seed(284611)
    frozen=m.Filter()
    helper=Pulse("bind")
    parent=Current(frozen,helper)
    selector,_=init(1,"full_context")
    x=torch.randn(8,24,128)
    heard=torch.ones(8,24,dtype=torch.bool)
    heard[2,10:]=False
    clear=torch.zeros_like(heard)
    clear[:,8]=True
    clear[0,4]=True
    s=parent.initial(len(x))
    u=parent(x,heard,clear,s,"split")
    def equal(q,b):
        return torch.equal(q[0],b[0])and all(torch.equal(a,c)for a,c in zip((*q[1],*q[2:]),(*b[1],*b[2:]),strict=True))
    for variant in VARIANTS:
        cell=Select(frozen,helper,selector,variant)
        w=cell(x,heard,clear,s,"split")
        assert equal(w,u)
        assert sum(v.numel()for v in cell.parameters())==sum(v.numel()for v in parent.parameters())+161
    selector.bias.fill_(-3.)
    for variant in VARIANTS:
        cell=Select(frozen,helper,selector,variant)
        w=cell(x,heard,clear,s,"split")
        assert torch.equal(w[-1],u[-1])
        assert torch.equal(w[2],u[2])==(variant=="hold")
        assert torch.equal(w[3],u[3])==(variant=="enter")
        assert (w[2]<=u[2]).all()and(w[3]>=u[3]).all()and not w[3][clear].any()
        assert w[3][~heard].eq(1.).all()and not w[2][~heard].any()
        assert w[0][2,9:].eq(w[0][2,9]).all()
        prefix=x.clone()
        prefix[:,:8]*=-2
        v=cell(prefix,heard,clear,s,"split")
        assert torch.equal(w[0][:,8:],v[0][:,8:])
        prefix=x.clone()
        prefix[:,12:]*=-2
        v=cell(prefix,heard,clear,s,"split")
        assert torch.equal(w[0][:,:12],v[0][:,:12])
    assert not torch.equal(features(x,x[:,:,:32]+.3,"lexical"),features(x,x[:,:,:32]+.3,"context"))
    print("SIEVE synthetic parity, no lookahead, absence, reset and selective controls passed")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()

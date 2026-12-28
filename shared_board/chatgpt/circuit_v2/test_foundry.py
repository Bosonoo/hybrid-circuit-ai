"""FOUNDRY. Loss equivalence, label separation and strict paired scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import validate,deck,SEEN,FRESH,ARMS,batch,OBJECTS,EVENTS
from foundry_audit import DECK


def loss():
    from foundry_teach import torch,parts_loss
    torch.set_num_threads(1)
    torch.manual_seed(2819607)
    for active in (True,False):
        x=torch.randn(2,36,requires_grad=True)
        g=torch.arange(36)%7
        if not active:g=g+1
        parts=(g==0,g==1,g>=2)
        a,b=parts_loss(*x,parts)
        assert torch.isfinite(a+b)
        (a+.7*b).backward()
        assert x.grad.isfinite().all()and x.grad.min()>0.
        if active:
            y=x.detach().clone().requires_grad_(True)
            u,v=[sum(w[p].mean()for p in parts)/3 for w in y]
            (u+.7*v).backward()
            assert torch.equal(u,a)and torch.equal(v,b)and torch.equal(x.grad,y.grad)


def cases():
    assert validate()==DECK
    assert set(SEEN).isdisjoint(FRESH)and sorted(x for pair in FRESH for x in pair)==list(range(8))
    # Two identical accounts and commands through the changed decision. Only the
    # demonstrated consequences and correct object can vary between assignments.
    for r in deck():
        j,pair,flip,goal,order,opening,roles,follow,branches=r
        assert roles[0][0]==OBJECTS[pair[flip^goal]]
        assert roles[1][0]in follow and roles[0][0]not in follow
        prompt=branches["split"][0]
        for k in (0,1):
            seen=prompt.index("the "+roles[k][0])
            assert 0<prompt.index(EVENTS[pair[goal^k]].result)-seen<34
        assert branches["act"][0]==prompt.removesuffix(" Say nothing yet.")+" "+branches["split"][1]
    for j in range(1,17):
        a,b=[batch(1,j,arm)for arm in ARMS]
        assert a[4:]==b[4:]and all(v[0]==w[0]for v,w in zip(a[:4],b[:4],strict=True))
        assert sum(v[1][0]!=w[1][0]for v,w in zip(a[:4],b[:4],strict=True))==2


if __name__=="__main__":
    cases()
    loss()
    print("FOUNDRY distinct game exposures and identical gradients on ordinary batches")

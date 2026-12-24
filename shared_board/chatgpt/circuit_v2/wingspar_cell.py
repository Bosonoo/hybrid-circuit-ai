"""WINGSPAR. Fixed-width competition over which memory values may change."""
import torch
from signpostr_world import Contrast

ARMS=("dense","eight","three","offset")
WIDTH=32


def permit(key,arm):
    assert key.ndim==2 and key.shape[-1]==WIDTH and arm in ARMS
    if arm=="dense":return torch.ones_like(key,dtype=torch.bool)
    n=3 if arm=="three"else 8
    priority=key.detach().abs().argsort(dim=-1,descending=True,stable=True)
    positions=priority[:,:n]
    if arm=="offset":positions=(positions+11)%WIDTH
    return torch.zeros_like(key,dtype=torch.bool).scatter_(1,positions,True)


class Spar(Contrast):
    def __init__(self,kind,arm):
        super().__init__(kind)
        assert arm in ARMS
        self.arm=arm

    def update(self,memory,key,mark):
        full=super().update(memory,key,mark)
        if self.arm=="dense":return full
        # Feedback timing and absence are handled in the original tick.
        return torch.where(permit(key,self.arm),full,memory)


def fixture():
    k=torch.zeros(2,WIDTH)
    k[1,30]=-1.
    k[1,14]=.99
    k[1,7]=-.98
    for arm,n in zip(ARMS,(32,8,3,8)):
        m=permit(k,arm)
        assert (m.sum(-1)==n).all()
        assert m[0].nonzero().flatten().tolist()==list(range(11,19)if arm=="offset"else range(n))
        assert torch.equal(m,permit(-k,arm))
        if arm=="three":assert m[1].nonzero().flatten().tolist()==[7,14,30]
        if arm=="offset":assert torch.equal(m,permit(k,"eight").roll(11,1))
    for kind in ("signed","gru"):
        x=torch.linspace(-.95,.95,WIDTH*2).view(2,-1)
        y=torch.linspace(-.2,.8,WIDTH*2).view(2,-1)
        label=torch.eye(2,15)
        parent=Contrast(kind)
        expected=parent.update(x,y,label)
        for arm in ARMS:
            q=Spar(kind,arm)
            q.load_state_dict(parent.state_dict())
            result=q.update(x,y,label)
            mask=permit(y,arm)
            assert torch.equal(result[mask],expected[mask])
            assert torch.equal(result[~mask],x[~mask])
            assert torch.isfinite(result).all()
            assert result.abs().max()<=1
            result.sum().backward()
            assert q.gates.weight_ih.grad.abs().max()>0
            assert q.initial(4).memory.shape==(4,32)

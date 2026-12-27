"""Small CPU-only cross-checks. No checkpoint or optimiser training required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeroom_run as h
import homeroom_pack as p
import homeroom_scores as g
from homeroom_run import torch


def check():
    assert h.ARMS==p.ALLOW and h.TOOLS==p.SCRIPTS
    assert set(p.scripts())=={q+".py" for q in h.TOOLS}
    seq=[h.review_position(k) for k in range(1,32001)]
    assert seq[100:110]==[-1,-1,-1,12,-1,-1,-1,-1,-1,-1]
    assert [j for j in seq if j>=0]==[x%360 for x in range(4000)]
    rates=[h.schedule(k) for k in range(1,32001)]
    assert min(rates[:20000])==max(rates)==.0003 and all(x>=y for x,y in zip(rates,rates[1:]))
    assert abs(rates[-1]-.000015)<1.e-12
    # Compare two separately back-propagated gradients with an explicit
    # weighted objective, then isolate the exact centre correction.
    for mode in h.ARMS:
        beta=.2 if mode in ("together","review") else 0.
        center=float(mode in ("together","home"))
        x=torch.tensor([-.8, .3, .6],dtype=torch.float64,requires_grad=True)
        y=x.detach().clone().requires_grad_(True)
        origin=x.detach().clone()
        loss=(x+.1).pow(2).sum()
        cost=(x-.7).pow(2).sum()
        a,b=[torch.autograd.grad(z,x)[0] for z in (loss,cost)]
        torch._foreach_lerp_([a],[b],beta)
        combined=(1.-beta)*(y+.1).pow(2).sum()+beta*(y-.7).pow(2).sum()
        combined.backward()
        assert torch.allclose(y.grad,a,rtol=0.,atol=1.e-14)
        blank=torch.zeros_like(y)
        flat=torch.nn.Parameter(origin.clone())
        ad=torch.optim.AdamW([flat],lr=rates[0],weight_decay=2.)
        flat.grad=blank
        ad.step()
        with torch.no_grad():
            torch._foreach_add_([flat],[origin],alpha=rates[0]*2*center)
        assert torch.allclose(flat,origin*(1.-.0006*(1.-center)),rtol=0.,atol=1.e-14)
    good=dict(held=1,visit_complete=35,creative_gain=1)
    assert g.mark(good,dict(delayed=1),103,25)["joint_writing"]==1
    assert g.mark(good,dict(delayed=1),102,25)["joint"]==0
    assert g.mark(dict(good,held=0),dict(delayed=1),114,25)["joint"]==0
    assert g.mark(good,dict(delayed=0),114,25)["joint"]==0
    assert g.mark(dict(good,creative_gain=0),dict(delayed=1),114,25)["joint_writing"]==0
    print("HOMEROOM controls checked",len(rates),sum(j>=0 for j in seq))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()

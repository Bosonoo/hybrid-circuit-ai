"""Public tests on generated currents. Never request an author or a checkpoint."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestpass_cell import torch,GuardCurrent,empty,scan,inject,GAIN,UNITS,CHANNELS,SIZE
from guestpass_cases import practice,STEPS,TWINS,case,SETS


def test():
    torch.manual_seed(24531)
    x=torch.rand(10,20,CHANNELS)
    x[:,:,:5]=x[:,:,:5].softmax(2)
    head=GuardCurrent()
    assert SIZE==805 and sum(q.numel()for q in head.parameters())==SIZE
    for arm in ("off","now","carry","cut"):
        power,_,z=scan(head,x,arm)
        assert not power.any()and not z.any()
    proposals=torch.randn(20,17)
    assert torch.equal(inject(proposals,power[0]),proposals)
    torch.nn.init.normal_(head.read.weight,std=.7)
    for arm in ("off","now","cut","carry","fixed"):
        x1,state,energy=scan(head,x,arm)
        assert state.abs().max()<=1. and x1.min()>=0. and x1.max()<=1.
        assert torch.equal(x1[4:],scan(head,x[4:],arm,state[3].clone())[0])
        change=scan(head,x[4:],arm,state[3].roll(1,0))[0]
        assert torch.equal(x1[4:],change)==(arm not in ("fixed","carry"))
        y=x.clone()
        y[4:]=0.
        assert torch.equal(scan(head,y,arm)[1][:4],state[:4])
        new=inject(proposals,x1[-1])
        assert torch.equal(new[:,0],proposals[:,0])and torch.equal(new[:,2:],proposals[:,2:])
        assert torch.allclose(new[:,1]-proposals[:,1],GAIN*x1[-1,:,0],atol=1.e-5)
        if arm=="off":assert torch.equal(new,proposals)
    for d in SETS:
        for q,r in TWINS:
            for j in range(48):
                a,b=(case(d,p,j)for p in (q,r))
                assert a["lines"][2:]==b["lines"][2:]and a["absent"]==0 and b["absent"]==1
    for i in (1,2,3):
        for step in (1,100,110,STEPS):
            example=practice(i,step)
            assert sum(sum(y)for x,y in example)==48
    print("GUESTPASS bounds, onset, neutral, continuity, swap, causality, practice and twins verified")


if __name__=="__main__":test()

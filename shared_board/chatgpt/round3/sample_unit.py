"""R3SAMPLE. Verify blind coarse panels, cost accounting and the forecast input."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sample_world import make_case,gallery,practice,optics,reduce,dims
from sample_cell import head,stop,latent
from sample_report import check


def verify():
    for family in "CG":
        y=torch.randn(10,12,generator=torch.Generator().manual_seed(40))
        assert head(family)(y).shape==(10,8) and latent(y).shape==(10,4)
    conf=torch.tensor([1.,1.,.5])
    change=torch.tensor([.11,.4,.1])
    assert stop(conf,change,2,"future").tolist()==[True,False,False]
    assert stop(conf,change,2,"confidence").tolist()==[True,True,False]
    assert stop(conf,change,2,"three").sum()==0 and stop(conf,change,6,"future").all()
    w=make_case(5461,16)[0].w
    for k in ("alias","crowd"):
        views=[gallery(w,47771,k,t) for t in range(3)]
        a,b,c=[reduce(dims(v.pixels)) for v in views]
        assert torch.equal(a,b) and torch.equal(a,c)
        assert (views[0].pixels!=views[1].pixels).flatten(1).any(1).all()
        assert torch.stack([p.count for p in views]).sum(0).eq(3).all()
    for i in range(4):
        d=practice(4000+i,96,i)
        assert d[-1].bincount().tolist()==[32,32,32] and d[1].shape==(96,128,128,3)
    print("both heads, forecast, prefix control, bit-identical periphery and practice counts ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    verify()

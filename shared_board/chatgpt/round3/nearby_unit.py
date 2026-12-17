"""R3FINDR. Check relative margin polarity and identity of sampled data."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from nearby_cell import (trained,unit,variants,project,vote,STATE,numeric)
from find_unit import check as original


@torch.inference_mode()
def check():
    original()
    m=trained("CPE1")
    g=torch.Generator().manual_seed(7259)
    for far in (True,False):
        y=torch.randint(6,(10,6),generator=g)
        plans=variants(y,far)
        assert plans.shape==(10,31,6) and torch.equal(plans[:,0],y)
        assert (plans[:,1:]!=y[:,None]).sum(2).eq(6 if far else 1).all()
        assert all(len(torch.unique(q,dim=0))==31 for q in plans)
        images=project(m,plans,torch.arange(10))
        assert torch.allclose(vote(images,images[:,0]),torch.ones(10),atol=1.e-4)
        assert vote(images,images[:,1]).max()<-.9999
    st=m.initial(3)
    assert sum(x[0].numel()*x.element_size() for x in numeric(st))==STATE
    # Opposing and equal residuals on synthetic orthogonal contacts.
    trial=torch.eye(4)[None]
    assert vote(trial,unit(trial[:,0]+trial[:,1])).item()==0.
    print("31 optical projections, bipolar response and state size ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()

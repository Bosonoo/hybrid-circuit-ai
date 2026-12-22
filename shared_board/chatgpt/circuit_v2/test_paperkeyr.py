"""PAPERKEYR. Site of intervention and unchanged owner behaviour."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperkeyr_build import Reader,body,cell
from paperkey_cell import COLS,LETTERS
from test_paperkey import fixture


def check():
    fixture()
    torch.set_num_threads(1)
    torch.manual_seed(62377)
    for family in ("circuit","gru"):
        base=body.Cell(family)
        w=torch.randn(32)
        x=torch.randn(4,16,40)
        x[:,:,39]=1.
        x[0,:,39]=0.
        x[1,7:,39]=0.
        y=torch.randn(4,16,COLS)
        before=base.empty(4,COLS)
        for mode in ("joint","first"):
            tested=Reader(base,mode,w if mode=="joint" else None)
            next1,p,v=base.tick(x,y,body.OWNER,before)
            next2,q,z=tested.tick(x,y,body.OWNER,before)
            assert torch.equal(p,q) and torch.equal(v,z)
            assert all(torch.equal(a,b) for a,b in zip(next1,next2))
            after=tested.inspect(x,y)
            assert not after[0].any() and not torch.equal(after,base.inspect(x,y))
            assert torch.allclose(after[:,:LETTERS],cell.display(base,x,y[:,:,:LETTERS],mode,w),atol=1e-6)
            assert torch.equal(tested.inspect(x,-y),-after)
            assert all(torch.equal(a,b) for a,b in zip(next1,next2))
    print("PAPERKEYR same owner and memory transitions, display intervention only")


if __name__=="__main__":
    with torch.no_grad():
        check()

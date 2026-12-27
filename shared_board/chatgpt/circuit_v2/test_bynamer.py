"""BYNAMER. Synthetic tests. Run without any saved checkpoint."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bynamer_cases as c
from bynamer_cell import compete,torch,ADDR,ADDED,m,F


def run():
    c.check()
    torch.set_num_threads(1)
    torch.manual_seed(94)
    keys=torch.eye(ADDR)[:5].repeat(4,1,1)
    keys[3,0]=0.
    spelling=torch.rand(4,5,ADDED)*2.-1.
    spelling[3,0]=0.
    memory=torch.zeros(4,ADDR,m.VALUE)
    memory[0,1,:ADDR]=1.
    memory[1,2,:ADDR]=-1.
    memory[:,3:5,:ADDR]=1.
    memory[3,2,:ADDR]=.675
    valid=torch.zeros(4,5,dtype=torch.bool)
    valid[:,:3]=True
    query=keys[:,0]
    stash=[x.clone()for x in (memory,query,keys,spelling,valid)]
    keep,text,w,force=compete(keys,spelling,valid,query,memory,"both")
    assert torch.equal(w.argmax(1),torch.tensor([1,2,0,2]))
    assert w[:,3:].count_nonzero()==0 and w[3,0]<.01
    assert torch.allclose(force[:,0],torch.tensor([1.,1.,0.,.5]),atol=1.e-5)
    assert torch.allclose(text,(w[:,None]@spelling).squeeze(1))
    assert keep.norm(dim=1).max()<=1.00001
    for method in c.METHODS:
        a,b,u,f=compete(keys,spelling,valid,query,memory,method)
        assert u.isfinite().all()and f.isfinite().all()and torch.equal(f,force)
        assert torch.equal(a[2],keep[2])
        if method=="flat":assert u[:3,0].min()>.99
        if method=="moved":assert u[:2].argmax(1).tolist()==[0,1]
    assert all(torch.equal(x,y)for x,y in zip((memory,query,keys,spelling,valid),stash,strict=True))
    print("BYNAMER synthetic evidence, displacement and masks passed")


if __name__=="__main__":run()

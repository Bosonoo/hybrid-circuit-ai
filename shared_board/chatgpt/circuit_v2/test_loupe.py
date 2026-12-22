from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loupe as l


def smoke():
    w=torch.tensor([[.1,.1,.5,.2],[.38,.38,.16,0.]])
    x=torch.eye(4).repeat(2,1,(l.cell.LINES*l.cell.DIGITS)//4)
    a=l.combine(w,x,torch.tensor([1,3]))
    b=l.combine(w,x,torch.tensor([2,1]))
    assert all(torch.equal(i,j) for i,j in zip(a[:-1],b[:-1]))
    assert not torch.equal(a[-1],b[-1])
    assert not a[3][1].any()
    for v in (a[0],a[1],a[2],a[-1]):
        assert torch.allclose(v.reshape(2,-1)[:,:4].sum(1),w.sum(1))
    assert (a[0][0,0,2]<a[1][0,0,2]<a[2][0,0,2]<a[3][0,0,2])
    assert l.c.lock()==l.u.LOCK
    print("LOUPE controls hold mass and ignore target outside the examiner")


if __name__=="__main__":
    torch.set_num_threads(1)
    smoke()

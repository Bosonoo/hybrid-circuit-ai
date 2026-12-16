"""Check the signed error limits on artificial voltages, independent of all fits."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from quiet_cell import Q,bands,bound,sides,SIDE


def probe():
    torch.set_num_threads(1)
    torch.manual_seed(15887)
    mass=bands("cpu")
    assert abs(float(mass.sum())-Q/(1-Q))<1.e-5
    axis=torch.arange(SIDE)
    j,i=torch.meshgrid(axis,axis,indexing="ij")
    n=16
    x,y=torch.randint(1,SIDE-1,(2,n))
    for h in (0,7,24,64,90,128):
        dims=(n,SIDE,SIDE,1)
        old=.125*torch.rand(dims)
        a=.9+.1*torch.rand(dims)
        k=.94*(torch.rand(dims)>.18)
        src=.125*(torch.rand(dims)>.999)*(k>0)
        def step(v):
            got=torch.stack(sides(v)).amax(0)
            return torch.lerp(v,torch.maximum(src,k*got),a)
        for _ in range(h):
            old=step(old)
        now=step(old)
        up,down=bound(now-old,i,j,x,y,mass)
        end=now
        for _ in range(350):
            end=step(end)
        assert float((step(end)-end).abs().max())<1.e-7
        for diff in sides(end-now):
            local=diff[torch.arange(n),y,x,0]
            assert (local<=up).all() and (-local<=down).all()
    print("Signed bounds contain all synthetic endpoint differences.")


if __name__=="__main__":
    probe()

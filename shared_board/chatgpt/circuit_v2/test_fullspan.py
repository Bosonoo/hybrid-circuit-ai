"""FULLSPAN. Verify additive signals, untouched parent and roles without any model weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fullspan_loss as new
from staystitch_loss import objective
from twinlamp_cell import Filter,torch,PARAMS
from twinlamp_cases import curriculum


def test():
    torch.set_num_threads(1)
    torch.manual_seed(411793)
    cell=Filter()
    x=torch.randn(8,12,128)
    live=torch.ones(8,12,dtype=torch.bool)
    y=torch.zeros_like(live,dtype=torch.long)
    y[:4,1:5]=1
    y[:4,6:9]=2
    y[1]=torch.where(y[0]==1,2,torch.where(y[0]==2,1,0))
    y[4,3:6]=1
    tags=torch.zeros(8,4,dtype=torch.bool)
    tags[:2,:2]=True
    tags[0,2]=True
    tags[7,0]=True
    assert sum(p.numel()for p in cell.parameters())==PARAMS==8966
    def grad(fn,mode):
        cell.zero_grad(set_to_none=True)
        loss,wt,diag=fn(cell,x,live,y,tags,mode)
        loss.backward()
        return loss.detach(),wt,torch.cat([v.grad.flatten() for v in cell.parameters()]),diag
    ref=grad(objective,"full")
    base=grad(new.objective,"full")
    assert all(torch.equal(v,w)for v,w in zip(ref[:3],base[:3],strict=True))
    put,select,both=[grad(new.objective,a)for a in new.ARMS]
    for mode in (put,select,both):
        assert torch.equal(mode[1],base[1])
        assert torch.isfinite(mode[2]).all()and not torch.equal(mode[2],base[2])
        assert (mode[-1]["positive"],mode[-1]["count"])==(3,5)
    assert torch.allclose(put[2]+select[2]-base[2],both[2],atol=5.e-6,rtol=0.)
    assert abs(float(both[0]+base[0]-put[0]-select[0]))<1.e-5
    tags[:,0]=True
    same=grad(new.objective,"together")
    old=grad(new.objective,"full")
    assert all(torch.equal(v,w)for v,w in zip(same[:3],old[:3],strict=True))
    for i in (1,2,3):
        earlier=curriculum(i)[:4096]
        assert sum(not u for q,u,v in earlier)==320 and sum(bool(v)for q,u,v in earlier)==2176
        assert sum(bool(u)and not v for q,u,v in earlier)==1600
    print("FULLSPAN fixed value and gradients, isolated factors, labels and empty panel")


if __name__=="__main__":test()

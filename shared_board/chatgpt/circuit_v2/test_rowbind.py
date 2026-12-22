"""ROWBIND. Check repeated occurrences, stop, empty pages and gradients without the model."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbind_fit as r
from rowbind_fit import t,cell


def test_control():
    x=torch.tensor([[[11,3,0],[11,99,3],[11,3,0],[0,0,0]],
                    [[0,0,0],[0,0,0],[0,0,0],[0,0,0]]])
    gold=torch.tensor([[11,3,0],[0,0,0]])
    real,noise=cell.fields(x,gold,1)
    assert real.tolist()==[[True,False,True,False],[False]*4]
    assert torch.equal(real.sum(1),noise.sum(1)) and not torch.equal(real,noise)
    e=torch.tensor([[.3,.4,.2,0.],[0.,0.,0.,0.]],requires_grad=True)
    loss=cell.cost(e,real)
    assert torch.allclose(loss,torch.tensor(.5).log().neg())
    loss.backward()
    assert e.grad.tolist()==[[-2.,0.,-2.,0.],[0.]*4]
    assert cell.cost(e[1:],real[1:])==0.
    assert len(t.practice())==4096
    assert t.lock()==t.lock()


if __name__=="__main__":
    test_control()
    print("ROWBIND",t.lock())

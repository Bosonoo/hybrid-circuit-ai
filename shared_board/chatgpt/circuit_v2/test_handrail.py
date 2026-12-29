"""No held prompts or training snapshots. Check anchor masks, equal exposure and gradient sign."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from handrail_fit import order,exposure,penalty,torch,setup


def test():
    setup()
    for i in range(1,4):
        assert exposure(i,"anchor")==exposure(i,"blend")!=exposure(i,"review")
        assert len({tuple((k,p)for k,p,s in order(i,a))for a in ("review","blend","anchor")})==1
    torch.manual_seed(6340)
    model=torch.randn(4,4,requires_grad=True)
    pred=model.log_softmax(1)
    ref=torch.eye(4).log_softmax(1)
    goal=torch.tensor([0,1,0,3])
    keep=torch.tensor([True,False,True,True])
    same,n=penalty(ref,ref,goal,keep)
    assert n==2 and abs(same)<1.e-5
    loss,n=penalty(pred,ref,goal,keep)
    loss.backward()
    assert n==2 and model.grad.isfinite().all()
    assert not model.grad[1:3].count_nonzero()and model.grad[0].norm()>0 and model.grad[3].norm()>0
    after=(model-.01*model.grad).log_softmax(1)
    assert penalty(after,ref,goal,keep)[0]<loss
    print("HANDRAIL practice order, contrast, ineligible gradients, sign and parity passed")


if __name__=="__main__":test()

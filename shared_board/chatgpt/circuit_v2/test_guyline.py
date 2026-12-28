"""GUYLINE. Numerical parity, feature masks and unchanged inference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guyline_fit import fit,drop,teach,torch,contact,held,fingerprint,ARMS,compare,FEATURE,BODY
from tailgate_fit import Gate
from loom_cell import VALUE


def test():
    torch.manual_seed(280512)
    original=Gate("last").eval().requires_grad_(False)
    n,t=4,12
    expected=drop((n,t,5*FEATURE),1,42)
    assert torch.equal(expected,drop(expected.shape,1,42))
    assert not torch.equal(expected,drop(expected.shape,2,42))
    x=expected.view(n,t,FEATURE,5)
    assert x[:,:,:,2].all()and x[:,:,BODY:].all()and (~x).any()
    assert torch.equal(x[:,:,:1].expand(-1,-1,BODY,-1),x[:,:,:BODY])
    seen=(torch.rand(n,t,FEATURE),torch.rand(n,t,VALUE),torch.ones((n,t),dtype=torch.bool))
    edges=torch.full((n,t),t)
    edges[:2,4]=1
    data=seen,torch.tensor((1,2,0,0)),torch.tensor((1,-1,-1,-1)),torch.tensor((8,-1,-1,-1)),edges
    reference=contact(original,"plain")
    def opt(net):
        return torch.optim.Adam([p for p in net.parameters()if p.requires_grad],lr=.001,foreach=False)
    ctl=fit.step(reference,opt(reference),data,True)
    check=original(seen)
    for arm in ARMS:
        model=contact(original,arm)
        before=held(model)
        assert compare(check,model(seen))
        adam=opt(model)
        value=teach(model,original,adam,data,arm,1,1)
        direct=compare(reference.state_dict().values(),model.state_dict().values())
        assert direct==(arm in ("plain","anchor"))
        if arm=="plain":assert all(v==value[k]for k,v in ctl.items())
        again=teach(model,original,adam,data,arm,1,2)
        assert again["dropped"]>0 and again["kl"]>=-1.e-6 and again["eligible"]==2
        assert held(model)==before and compare(model(seen),model(seen))
        assert compare(check,original(seen))
    print("GUYLINE pass",value["dropped"])


if __name__=="__main__":
    fit.setup()
    test()

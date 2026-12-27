"""Verify the extra owner-response timing path in isolation, with new random contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foyer_teach as lab
from foyer_teach import torch,nn
from types import SimpleNamespace as Obj


class Echo(nn.Module):
    def forward(self,x,m,r):
        return x,m,r


def check():
    torch.manual_seed(1687)
    layer=Echo()
    base=lab.Goal(640,"fade",False)
    nn.init.normal_(base.send.weight,std=.05)
    goal=lab.extend(base)
    mock=Obj(returning=lab.link("cpu"),writer=Obj(goal=goal,base=Obj(layers=[layer])))
    seq=torch.tensor([[0,1,13,14,3,2,17,18,3,1,11,3,2,3,0],
                      [0,1,14,13,3,2,14,15,3,1,22,3,2,3,0]])
    n,l=seq.shape
    x=torch.randn(n,l,640)
    x[1,2:4]=x[0,2:4].flip(0)
    x[1,10]=x[0,10]
    old,prev=base(x,seq,base.initial(n))
    front=goal.contacts(lab.book_cell.norm(x)).float().tanh()
    def probe(arm,data=x,tok=seq,start=None,cut=False):
        init=start if start is not None else goal.initial(n)
        with lab.routed(mock,arm,cut):
            y,state=goal(data,tok,init)
            z,flag,r=layer(data,11,False)
            assert flag==11 and not r
            return y,state,z
    for arm in lab.ARMS:
        mock.returning.zero_grad(set_to_none=True)
        y,tail,z=probe(arm)
        assert torch.equal(y,old)and torch.equal(z,x)
        assert all(torch.equal(a,b)for a,b in zip(prev,tail[:-1],strict=True))
        assert tail[-1].shape==(n,128)and not tail[-1].any()
        z.square().mean().backward()
        g=mock.returning.weight.grad
        assert g.any()and g.isfinite().all()
    nn.init.normal_(mock.returning.weight,std=.05)
    variation=[]
    for arm in lab.ARMS:
        rx=lab.RATES[arm]
        y,state,z=probe(arm)
        assert torch.equal(x,probe(arm,cut=True)[2])
        assert not torch.equal(x,z)
        # A new request or a reset clears this one path. A response cannot overwrite it.
        off=[0,1,2,3,9,10,14]
        assert torch.equal(z[:,off],x[:,off])
        one=rx*(front[:,3]+(1-rx)*front[:,2])
        two=front[:,10]*rx
        h=None
        for i in range(l):
            a,h,b=probe(arm,x[:,i:i+1].contiguous(),seq[:,i:i+1],h)
            torch.testing.assert_close(b[:,0],z[:,i],atol=4.e-6,rtol=2.e-5)
            value=one if 3<=i<9 else two if 10<=i<14 else rx*front[:,2]if i==2 else torch.zeros_like(one)
            torch.testing.assert_close(h[-1],value)
        flip=x.clone()
        flip[:,6:]=-x[:,6:]
        assert torch.equal(z[:,:6],probe(arm,flip)[2][:,:6])
        v=x.clone().requires_grad_()
        value=probe(arm,v)[2][:,8].sum()
        grad=torch.autograd.grad(value,v)[0]
        assert grad[:,2:4].any() and not grad[:,[0,1,4,5,6,7,9,10,11,12,13,14]].any()
        variation.append(z)
        assert not layer._forward_pre_hooks and not goal.tap._forward_pre_hooks
    assert not torch.equal(*variation)
    try:
        with lab.routed(mock,"slow"):
            raise RuntimeError("test release on failure")
    except RuntimeError:
        pass
    assert goal.speed=="fast"and not layer._forward_pre_hooks and not goal.tap._forward_pre_hooks
    assert mock.returning.weight.numel()==81920
    print("FOYER old outputs, gradients, piece order, held state, chunks, causality, reset, removal verified")


if __name__=="__main__":check()

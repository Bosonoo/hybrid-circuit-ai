"""STAGECALL. Test the causal contact without any real writer or held target."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_teach as t
from stagecall_teach import torch,nn
from types import SimpleNamespace as Obj


class Add(nn.Module):
    def forward(self,x,m,reset):return x,m,reset


def check():
    torch.manual_seed(2993)
    layer=Add()
    mock=Obj(returning=t.link("cpu"),writer=Obj(goal=Obj(send=nn.Linear(128,640,bias=False)),
        base=Obj(layers=[layer])))
    x=torch.randn(6,31,640)
    req=torch.randn(6,31,128)
    req[:,:11]=0.
    def probe(arm,x=x,req=req,cut=False):
        with t.routed(mock,arm,cut=cut):
            _=mock.writer.goal.send(req)
            return layer(x,1,False)[0]
    for arm in t.q.ARMS:
        mock.returning.zero_grad(set_to_none=True)
        y=probe(arm)
        assert torch.equal(y,x)
        y.mean().backward()
        assert torch.isfinite(mock.returning.weight.grad).all()and mock.returning.weight.grad.any()
    nn.init.normal_(mock.returning.weight,std=.05)
    req2=req.clone()
    req2[:,15:]*=-1.
    swapped=x.clone()
    swapped[:,15:]*=-1.
    for arm in t.q.ARMS:
        mock.returning.zero_grad(set_to_none=True)
        x1=x.detach().requires_grad_()
        r1=req.detach().requires_grad_()
        y=probe(arm,x1,r1)
        assert torch.equal(y[:,:11],x[:,:11])and not torch.equal(y,x)
        assert torch.equal(x,probe(arm,cut=True))
        assert torch.equal(y[:,:15],probe(arm,req=req2)[:,:15])
        assert torch.equal(y,probe(arm,req=req2))==(arm=="local")
        assert torch.equal(y[:,:15],probe(arm,x=swapped)[:,:15])
        y.square().mean().backward()
        assert x1.grad.any()and mock.returning.weight.grad.any()
        assert (r1.grad is not None and bool(r1.grad.any()))==(arm=="request")
        assert layer(x,1,False)[0]is x
        assert not layer._forward_pre_hooks and not mock.writer.goal.send._forward_pre_hooks
    try:
        with t.routed(mock,"local"):raise RuntimeError("check hook release")
    except RuntimeError:pass
    assert not layer._forward_pre_hooks and not mock.writer.goal.send._forward_pre_hooks
    assert mock.returning.weight.numel()==81920
    from collections import Counter
    for i in (1,2,3):
        for j in (1,3,319):
            a,b=t.q.batch(i,j)[2:4]
            assert Counter(t.q.pattern.findall(a[-2][0]))==Counter(t.q.pattern.findall(b[-2][0]))
            assert a[-2][1]!=b[-2][1]and a[:-2]==b[:-2]
    print("STAGECALL neutral parity, live mask, same-word contrast, causal gradients, removal verified")


if __name__=="__main__":check()

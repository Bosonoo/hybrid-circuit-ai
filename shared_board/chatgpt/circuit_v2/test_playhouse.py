"""PLAYHOUSE. Independent checks on causal training, prompt parity and the rating control."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_teach as lab
import playhouse_cases as w
from playhouse_teach import torch,nn
from playhouse_mask import index,lessons,overlaps,placement


class Trace(nn.Module):
    def __init__(self):
        super().__init__()
        self.x=nn.Linear(3,17)
        self.previous=nn.Linear(15,17,bias=False)

    def forward(self,x,prev):
        p=self.x(x)+2*self.previous(prev)
        return p,p.softmax(1)[:,2:],None


def run():
    torch.manual_seed(73137)
    t=Trace().double()
    starts=[0,2,8,23,24]
    n=36
    x=torch.randn(n,3,dtype=torch.float64,requires_grad=True)
    prior=torch.randn(n,17,dtype=x.dtype,requires_grad=True)
    opened=torch.zeros(n,dtype=torch.bool)
    opened[starts]=True
    slow=lab.serial(t,x,prior,opened)
    fast=lab.parallel(t,x,prior,opened)
    exact=lab.parallel(t,x,prior,opened,n)
    assert torch.allclose(slow,exact,rtol=0.,atol=1.e-13)
    early=[j-max(k for k in starts if k<=j)<lab.PASSES for j in range(n)]
    assert torch.allclose(fast[early],slow[early],atol=1.e-13,rtol=0.)
    assert (fast-slow).abs().max()>1.e-12
    loss=fast[12].square().mean()+fast[7,1]
    loss.backward()
    assert (x.grad[2:8].abs().sum(1)>0).all()and (x.grad[8:13].abs().sum(1)>0).all()
    assert not x.grad[:2].any()and not x.grad[13:].any()
    assert not prior.grad[~opened].any()and prior.grad[8].abs().sum()>0
    assert not prior.grad[0].any()
    assert all(v.grad.isfinite().all()and v.grad.abs().sum()>0 for v in t.parameters())
    with torch.no_grad():
        copy=x.clone()
        copy[:8]+=42
        assert torch.equal(fast[8:],lab.parallel(t,copy,prior,opened)[8:])
        copy=x.clone()
        copy[13:]+=42
        assert torch.equal(fast[:13],lab.parallel(t,copy,prior,opened)[:13])
    for i in (1,2,3):
        for j in (1,4,100,319,640):
            pairs=w.pair(i,j)
            assert pairs==w.pair(i,j)
            for a,b in pairs[:4]:
                assert a[:3]==b[:3]and a[-1]==b[-1]and a[3]!=b[3]and a[4]!=b[4]
                assert all(s[1:]==r[1:]for s,r in zip(a,b,strict=True))
                assert sorted("".join(s[0]for s in a))==sorted("".join(s[0]for s in b))
            for a,b in pairs[4:]:assert a==b
    target="clock"
    other="lamp"
    chosen,=lessons(1,None)
    assert len(index(0,chosen))==36
    need,act,end=w.event.SCENES[target].lessons[0]
    first="Ada had the clock. "
    text=first+need+" Ada "+act.replace("~",target)+". "+end
    assert overlaps(text,target,0,chosen)["complete_lesson"]
    assert not overlaps(text,other,0,chosen)["both"]
    assert not overlaps(first+end+" "+need,target,0,chosen)["both"]
    changed=placement(text,target,"Ada",other,chosen)
    assert changed["stated"]==changed["fitted"]==1
    assert not placement(text,other,"Ada",target,chosen)["fitted"]
    print("PLAYHOUSE exact initial recurrence, isolated replies and gradients, matched practice, evidence audit passed.")


if __name__=="__main__":run()

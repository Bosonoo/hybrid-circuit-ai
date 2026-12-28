"""BOWLINE. Change first-contact strength only after a route has won by itself."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_cell as prior
from pilothouse_cell import torch,F,ADDR,WIDTH,BITS,POWER
MODES=("original","family","root")


def strength(order,method):
    assert method in MODES and order.size(1)==4
    p=order.softmax(1)
    a,b=p.topk(2,dim=1).values.square().unbind(1)
    diff=a-b
    win=p.argmax(1)
    if method=="root":diff=diff.sqrt()
    if method=="family":
        total=p[:,2:].sum(1)
        rival=p[:,:2].amax(1)
        diff=(total.square()-rival.square()).clamp(0.,1.)
    return (diff*((win>=2)&(a>b)))[:,None]


def apply(method,old,prime,line,order,steps,raw,mode):
    assert mode=="joint"
    v,p,q,base=prior_offer(old,prime,line,order,steps,raw,mode)
    assert torch.equal(strength(order,"original"),base)
    if method=="original":return v,p,q,base
    share=strength(order,method)
    assert ((share>=0)&(share<=1.)).all()and not (q*share).count_nonzero()
    if torch.equal(share,base):return v,p,q,base
    first=prior.change(prime,line,q)
    answer=F.normalize(raw[:,ADDR:ADDR+WIDTH*BITS].reshape(len(old),WIDTH,BITS),dim=-1,eps=.05)
    yes=(steps>0)[:,None]
    pulse=torch.lerp(first,POWER*torch.where(yes,line[2:3],line[0:1]),share)
    lexical=torch.lerp(old[:,WIDTH:2*WIDTH],answer,(share*yes)[:,:,None])
    signal=torch.cat((old[:,:WIDTH],lexical,old[:,2*WIDTH:]),1)
    assert signal.isfinite().all()and signal.abs().max()<=1.0001 and pulse.abs().max()<=POWER
    return signal,pulse,q,share


prior_offer=prior.offer


def check():
    torch.manual_seed(2904)
    order=torch.tensor([[0.,1.,2.,3.],[2.,1.,0.,3.],[4.,1.,2.,3.],
             [0.,4.,3.,2.],[0.,1.,3.,3.],[1.,1.,1.,1.],[1.,2.,4.,1.],[1.,1.,8.,0.]])
    n=len(order)
    line=torch.eye(17)[list(prior.LINKS)]
    steps=torch.tensor([6,6,0,0,1,0,1,0])
    old=torch.randn(n,15,32).tanh()
    base=torch.randn(n,17)
    raw=torch.randn(n,256).tanh()
    args=old,base,line,order,steps,raw,"joint"
    a,b,d=[apply(m,*args)for m in MODES]
    assert all(torch.equal(x,y)for x,y in zip(a,prior_offer(*args),strict=True))
    assert a[3][0]<b[3][0]and a[3][0]<d[3][0]
    for y in b,d:
        assert torch.equal(a[2],y[2])
        for u,v in zip(a,y,strict=True):assert torch.equal(u[2:6],v[2:6])
        assert torch.equal(y[0][-1],old[-1])
        assert y[1][-1].argmax().item()==1
        assert not y[3][4:6].count_nonzero()
        assert torch.equal(y[0][:,:5],old[:,:5])and torch.equal(y[0][:,10:],old[:,10:])
    print("BOWLINE checks",n,"parity, quiet, absence, ties and current bounds")


if __name__=="__main__":check()

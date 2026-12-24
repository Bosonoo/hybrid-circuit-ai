"""TWINASKR. Two passive voltage compartments, one local activity output."""
from itertools import product
import torch
from torch import nn
from torch.nn.functional import softplus
import twinask_cases as old
import mandate_cell as prior

ARMS=("pooled","near","far","alternating")
BACKGROUNDS=("The dog is asleep.","The letter is on my desk.",
    "A train went by.","The ink has dried.","The last page was blank.",
    "The window is to my left.","I liked the ending.","It was a stormy night.")
PAIRS=(("a reply","a drawing"),("a written answer","an illustration"),
       ("a short message","a sketch"),("a typed note","a picture"))
REQUESTS=(("I need you to send {}.","I do not need you to send {}."),
          ("Please make {} now.","Please don't make {} now."),
          ("I am asking for {}.","I am not asking for {}."),
          ("Send me {} today.","Do not send me {} today."),
          ("I would like {} now.","I would not like {} now."),
          ("I'd welcome {} here.","I wouldn't welcome {} here."),
          ("I want to see {}.","I don't want to see {}."),
          ("Prepare {} for me.","Do not prepare {} for me."))


def new():
    out=[]
    assert not set(PAIRS)&set(old.NOUNS+old.NEW)
    for j,args in enumerate(product(BACKGROUNDS,PAIRS,REQUESTS,(False,True))):
        for s,u in old.responses(*args,True):
            out.append(("branch",j,u,s,""))
    strings={v[3].lower() for v in out}
    assert len(strings)==len(out)==1536
    assert not strings&{v[3].lower()for v in old.panel()}
    return out


def split(s,d,e,i,f):
    e1=f*e
    i1=(1-f)*i
    e2=(1-f)*e
    i2=f*i
    a=1.125+e1+i1
    b=1.125+e2+i2
    det=a*b-.25
    q=.5*s+e1-i1
    r=.5*d+e2-i2
    return (b*q+.5*r)/det,(a*r+.5*q)/det


class Node(nn.Module):
    def __init__(self,i,arm):
        super().__init__()
        assert arm in ARMS
        original=prior.create(i,"ordered")
        self.stem=original.stem
        self.act=original.act
        self.n=sum(v.numel()for v in self.parameters())
        assert self.n==24699
        self.register_buffer("frac",dict(near=torch.ones(24),far=torch.zeros(24),
             pooled=torch.full((24,),.5),alternating=torch.arange(24).remainder(2).float())[arm])

    def forward(self,x,kind="actual"):
        if kind not in ("actual","swapped","single"):raise ValueError(kind)
        keep=x.any(-1).bool()
        e,i=softplus(self.stem(x.float())).chunk(2,-1)
        s=e.new_zeros(len(x),24)
        d=torch.zeros_like(s)
        f=1-self.frac if kind=="swapped"else self.frac
        for t in range(x.shape[1]):
            if kind=="single":
                a=(s+e[:,t]-i[:,t])/(1.25+e[:,t]+i[:,t])
                b=a
            else:
                a,b=split(s,d,e[:,t],i[:,t],f)
            s=torch.where(keep[:,t,None],a,s)
            d=torch.where(keep[:,t,None],b,d)
        return self.act(d if kind=="swapped" else s)


@torch.no_grad()
def validate(i,x):
    generator=torch.Generator().manual_seed(315403+i)
    s,d=(2*torch.rand((96,24),generator=generator)-1 for _ in range(2))
    e,g=(torch.exp(6*torch.rand((96,24),generator=generator)-3) for _ in range(2))
    f=torch.rand((96,24),generator=generator)
    a,b=split(s,d,e,g,f)
    assert max(a.abs().max(),b.abs().max())<=1
    delta=max(float(((1.125+e*f+g*(1-f))*a-.5*b-(.5*s+f*e-(1-f)*g)).abs().max()),
              float(((1.125+e*(1-f)+g*f)*b-.5*a-(.5*d+(1-f)*e-f*g)).abs().max()))
    assert delta<1.e-5
    swapped=pooled=0.
    for arm in ARMS:
        net=Node(i,arm)
        y=net(x)
        swapped=max(swapped,float((net(x,"swapped")-y).abs().max()))
        if arm=="pooled":pooled=float((net(x,"single")-y).abs().max())
        assert torch.equal(net.act(torch.zeros_like(y[:,:1]).expand(-1,24)),net(torch.zeros_like(x)))
    assert max(swapped,pooled)<1.e-5
    return dict(residual=delta,swap=swapped,pooled=pooled)

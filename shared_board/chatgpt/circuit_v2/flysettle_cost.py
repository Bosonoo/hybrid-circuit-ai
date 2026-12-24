"""FLYSETTLE. Same numerical models as FLYFOLD. Only the training cost changes."""
import torch
from flyfold_cell import make
from flyswap_run import c,lib,seal

FAMILIES=("slots","local","tied","hybrid")
COURSES=("original","match","own","mean")
PLAIN=("gru5","gru49")


def alignment(state,logits,target,course):
    """T,B,D. State is observed after the blank following each contact."""
    assert course in COURSES and len(state)==4
    with torch.no_grad():
        byperson=state.new_zeros((6,len(state[0])))
        byperson.scatter_(0,target[:1],1.)
        count=byperson.sum(1)
        present=count>0
        prototypes=(byperson@state[0])/count.clamp(min=1)[:,None]
        available=present[target[1:]]
        if course=="match":
            reference=prototypes[target[1:]]
        elif course=="own":
            q=logits[1:].masked_fill(~present,-torch.inf).softmax(-1)
            reference=q@prototypes
        else:
            reference=prototypes[present].mean(0)[None,None,:].expand_as(state[1:])
        assert not reference.requires_grad
    distances=(state[1:]-reference).square().mean(-1)
    return (distances*available).sum()/available.sum().clamp(min=1),int(available.sum())


def step(m,opt,i,j,course):
    opt.zero_grad(set_to_none=True)
    x,y,e=c.training(i,j)
    out,state=m.flow(x)
    l=out[e]
    loss=torch.nn.functional.cross_entropy(l.flatten(0,1),y.flatten())
    aux,used=alignment(state[e],l,y,course)
    total=loss if course=="original" else loss+2*aux
    assert torch.isfinite(total)
    total.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(loss.detach()),norm=float(grad),data=seal(x,y),state=seal(out,state),
                right=int((l.argmax(-1)==y).sum()),end=lib.digest(m),align=float(aux.detach()),used=used)


def verify(i):
    x,y,e=c.training(i,1)
    for a in FAMILIES:
        m=make(a,i)
        l,z=m.flow(x)
        assert not (z.lt(0)|z.gt(1)).any()
        x2=x.clone()
        x2[10:]=0.
        assert torch.equal(m.flow(x2)[0][:10],l[:10])
        assert torch.equal(m.flow(x[9:],z[8])[0],l[9:])
        for course in COURSES:
            w=z[e].detach().requires_grad_(True)
            q=l[e].detach().requires_grad_(True)
            d,n=alignment(w,q,y,course)
            d.backward()
            assert w.grad[0].eq(0).all()and w.grad[1:].abs().sum()>0 and q.grad is None
            assert torch.isfinite(d)and n>0
            y2=y.clone()
            y2[0]=3
            y2[1:]=1
            val,r=alignment(z[e],l[e],y2,course)
            assert not r and float(val.detach())==0.
        assert torch.equal(m.flow(x)[1],z)
        m1=make(a,i)
        m2=make(a,i)
        from flyswap_run import step as reference
        one=step(m1,torch.optim.Adam(m1.parameters(),lr=.01,foreach=False),i,1,"original")
        two=reference(m2,torch.optim.Adam(m2.parameters(),lr=.01,foreach=False),i,1)
        assert two.items()<=one.items()

"""HALLPASS. Specialised supervision only in the practice path of the existing command layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import hallpass_cases as c
import ballotboxr_teach as guide
from ballotboxr_teach import schedule,pin,fingerprint,views

PINS=(
("47be7115d96b7629febd08e9f60e8eb298b1d024fbd80d855a45b661f4a8c529","4238d8e04a6297da4ad58049ef8cca39467d644d18e7d6079a451accefcf9f07","28702908058189d3f71718c6d17d57890acc078ad6ed6035d1daa65459b256da"),
("822952df9b00999f581ebfe3ba201ee894fd7a1b4216c853f64a0d73e1473ea4","f5d0b37dc1482402bb5faa7bbef0fafa77b94deb2e89f959f770bda1f1f7b789","6d7369cdf66539a3a62050345ba22b2f383f83c3b3d9864217b96b3ea5ec8541"),
("64992a049870ad7fbe22bb7041a0531aa6085070287b48ec12421f0de1f01d68","39faf689785cb9072537c1e1ef21162fd182dddf5896ed0499c079670d297d18","74e4e8db69de4052f09544011d50bf211b680dba7d4e3929f70270c8b828aa53"))
N=300


@torch.no_grad()
def packets(s,net,before,i,a,earlier,watch):
    primary,marked=earlier
    seq=c.data(i,a,primary)
    assert pin(seq)==PINS[i-1][c.ARMS.index(a)]
    tags=dict(course=pin(seq),unique=len(set(v for v,y in seq)),
              words=sum(len(c.pattern.findall(v))for v,y in seq),characters=sum(len(v)for v,y in seq),
              order=pin(schedule(i)),spans=pin(marked))
    result=[]
    for k in range(0,len(seq),N):
        if k%(8*N)==0:watch()
        examples=seq[k:k+N]
        x,_,valid=s.lines([u[0]for u in examples])
        pack,address=views(net,x,valid)
        expected=before(*pack)[0]
        if k==0:
            logits,old=net(x,valid)
            assert torch.equal(logits,pack[-1])and torch.equal(old,address)
        y=torch.tensor([v for u,v in examples])
        target=torch.zeros_like(valid)
        for t in range(N):
            r,m=divmod(k+t,30)
            if m>=22:continue
            q=22*r+m
            assert primary[q]==examples[t]
            b,e=marked[q]
            if b>=0:target[t,b:e]=True
        assert int((y<0).sum())==100 and int(target.any(1).sum())==80 and not(target&~valid).any()
        assert set(y.tolist())=={-1,0,1,2}
        result.append((*pack,y,target,expected))
    assert len(result)==64
    tags["features"]=pin([fingerprint(p)for p in result])
    return result,tags


def update(net,opt,block,j):
    *v,y,labels,past=block
    opt.zero_grad(set_to_none=True)
    active=y.ge(0)
    logits,mass,_=net(*v)
    if j==1:assert torch.equal(logits,past)
    w=F.pad(1./y[active].bincount().float(),(0,2))
    action=F.cross_entropy(logits[active],y[active],weight=w)
    retain=(logits[~active]-past[~active]).square().mean()
    guided=labels.any(1)
    attention=mass[guided]
    inside=attention.masked_fill(~labels[guided],-1.e4)
    contact=(attention.logsumexp(1)-inside.logsumexp(1)).mean()
    cost=action+.1*retain+.25*contact
    assert cost.isfinite()
    cost.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if j==1:assert all(p.grad is not None and bool(p.grad.abs().sum())for p in net.parameters())
    opt.step()
    return dict(j=j,cost=float(cost.detach()),norm=float(norm),
          pieces=[float(x.detach())for x in (action,retain,contact)],
          right=int(logits[active].argmax(1).eq(y[active]).sum()),
          prior=int(logits[~active].argmax(1).eq(past[~active].argmax(1)).sum()))


@torch.no_grad()
def measure(net,batches):
    counts=torch.zeros(4,dtype=torch.long)
    for *x,y,mask,past in batches:
        z=net(*x)[0].argmax(1)
        counts+=torch.stack([((y==i)&(z!=i)).sum()for i in (2,0,1)]+[((y<0)&(z!=past.argmax(1))).sum()])
    return counts.tolist()
